# Run the Valgrind-based C/C++ backend for OPT and produce JSON to
# stdout for piping to a web app, properly handling errors and stuff

# Created: 2016-05-09
# Runs under python3 in the cpp-tutor tracer image (Ubuntu 24.04); kept
# Python 2 compatible, which costs nothing.

from __future__ import print_function

import io
import json
import os
import time
from subprocess import Popen, PIPE
import re
import sys

from step_limits import VGTRACE_BYTE_BUDGET, VALGRIND_WALL_SECONDS

VALGRIND_MSG_RE = re.compile(r'==\d+== (.*)$')

# Text-mode pipes. The guest's own stderr reaches us through Valgrind's stderr
# pipe, so a program printing a non-UTF-8 byte would make a strict Python 3
# decode raise and lose the whole trace; replace undecodable bytes instead.
# (Python 2's Popen has no `errors`, and never decoded anyway.)
TEXT_PIPES = dict(universal_newlines=True)
if sys.version_info[0] >= 3:
    TEXT_PIPES['errors'] = 'replace'
end_of_trace_error_msg = None

DN = os.path.dirname(sys.argv[0])
if not DN:
    DN = '.' # so that we always have an executable path like ./usercode.exe
USER_PROGRAM = sys.argv[1] # string containing the program to be run
LANG = sys.argv[2] # 'c' for C or 'cpp' for C++
USER_INPUT = ""

prettydump = ('--prettydump' in sys.argv)

if len(sys.argv) > 3:
    thrid_argument_is_input = (sys.argv[3] != '--prettydump')
    if thrid_argument_is_input:
        USER_INPUT = sys.argv[3]


if LANG == 'c':
    CC = 'gcc'
    DIALECT = '-std=' + os.environ.get('CPP_TUTOR_C_STD', 'c17')
    FN = 'usercode.c'
else:
    CC = 'g++'
    DIALECT = '-std=' + os.environ.get('CPP_TUTOR_CXX_STD', 'c++17')
    FN = 'usercode.cpp'

F_PATH = os.path.join(DN, FN)
VGTRACE_PATH = os.path.join(DN, 'usercode.vgtrace')
EXE_PATH = os.path.join(DN, 'usercode.exe')
VG_STDOUT_PATH = os.path.join(DN, 'usercode.vgstdout')
VG_STDERR_PATH = os.path.join(DN, 'usercode.vgstderr')

# get rid of stray files so that we don't accidentally use a stray one
for f in (F_PATH, VGTRACE_PATH, EXE_PATH, VG_STDOUT_PATH, VG_STDERR_PATH):
    if os.path.exists(f):
        os.remove(f)

# write USER_PROGRAM into F_PATH
with open(F_PATH, 'w') as f:
    f.write(USER_PROGRAM)

# compile it!
# -gdwarf-2: the OPT DWARF reader in the patched Valgrind is only proven on v2.
p = Popen([CC, DIALECT, '-ggdb', '-gdwarf-2', '-O0', '-fno-omit-frame-pointer', '-o', EXE_PATH, F_PATH],
          stdout=PIPE, stderr=PIPE, **TEXT_PIPES)
(gcc_stdout, gcc_stderr) = p.communicate()
gcc_retcode = p.returncode

if gcc_retcode == 0:
    print('=== gcc stderr ===', file=sys.stderr)
    print(gcc_stderr, file=sys.stderr)
    print('===', file=sys.stderr)

    # run it with Valgrind
    # stock Valgrind + cpp-tutor's tracer/patches, built by tracer/Dockerfile
    VALGRIND_EXE = os.path.join(DN, 'valgrind/inst/bin/valgrind')
    # Valgrind's stdout/stderr go to FILES, not pipes: the watchdog below
    # polls without reading, so a pipe deadlocks as soon as Valgrind writes
    # more than its buffer (64 KB) -- e.g. Valgrind 3.28's own DWARF warnings
    # on amd64, or a guest writing to stderr -- and every such trace stalled
    # until the wall-clock watchdog killed it, truncated and mislabelled.
    with open(VG_STDOUT_PATH, 'w') as vg_out, open(VG_STDERR_PATH, 'w') as vg_err:
        # tricky! --source-filename takes a basename only, not a full pathname:
        valgrind_p = Popen(['stdbuf', '-o0', # VERY IMPORTANT to disable stdout buffering so that stdout is traced properly
                            VALGRIND_EXE,
                            '--tool=memcheck',
                            '--source-filename=' + FN,
                            '--trace-filename=' + VGTRACE_PATH,
                            EXE_PATH],
                           stdout=vg_out, stderr=vg_err, stdin=PIPE, **TEXT_PIPES)

        valgrind_p.stdin.write(USER_INPUT)
        valgrind_p.stdin.close()
        valgrind_p.stdin = None  # py2 communicate() would flush the closed pipe

        # cpp-tutor watchdog: MAX_STEPS in mc_translate.c bounds how many records
        # valgrind writes, but not their SIZE or the wall clock between them. A
        # program with a big live data structure dumps ~50KB per step and grows
        # the vgtrace past what the postprocessor can chew inside the backend's
        # request timeout (it OOMs the 256MB container). Kill valgrind once the
        # trace outgrows its byte budget or the stage its wall budget; the
        # partial vgtrace up to that point is still perfectly decodable and gets
        # labeled as truncated (--trace-truncated below).
        trace_truncated = False
        watchdog_deadline = time.time() + VALGRIND_WALL_SECONDS
        while valgrind_p.poll() is None:
            too_big = (os.path.exists(VGTRACE_PATH) and
                       os.path.getsize(VGTRACE_PATH) > VGTRACE_BYTE_BUDGET)
            if too_big or time.time() > watchdog_deadline:
                trace_truncated = True
                try:
                    valgrind_p.kill()
                except OSError:
                    pass  # exited between poll() and kill()
                break
            time.sleep(0.25)

        valgrind_p.wait()

    def read_text(path):
        with io.open(path, encoding='utf-8', errors='replace') as fh:
            return fh.read()
    valgrind_stdout = read_text(VG_STDOUT_PATH)
    valgrind_stderr = read_text(VG_STDERR_PATH)
    valgrind_retcode = valgrind_p.returncode

    print('=== Valgrind stdout ===', file=sys.stderr)
    print(valgrind_stdout, file=sys.stderr)
    print('=== Valgrind stderr ===', file=sys.stderr)
    print(valgrind_stderr, file=sys.stderr)

    error_lines = []
    in_error_msg = False
    if valgrind_retcode != 0: # there's been an error with Valgrind
        for line in valgrind_stderr.splitlines():
            m = VALGRIND_MSG_RE.match(line)
            if m:
                msg = m.group(1).rstrip()
                #print(msg, file=sys.stderr)
                if 'Process terminating' in msg:
                    in_error_msg = True

                if in_error_msg:
                    if not msg:
                        in_error_msg = False

                if in_error_msg:
                    error_lines.append(msg)

        #print(error_lines, file=sys.stderr)
        if error_lines:
            end_of_trace_error_msg = '\n'.join(error_lines)


    # convert vgtrace into an OPT trace

    # TODO: integrate call into THIS SCRIPT since it's simply Python
    # code; no need to call it as an external script
    POSTPROCESS_EXE = os.path.join(DN, 'vg_to_opt_trace.py')
    args = [sys.executable, POSTPROCESS_EXE]
    if prettydump:
        args.append('--prettydump')
    else:
        args.append('--jsondump')
    if end_of_trace_error_msg:
        args += ['--end-of-trace-error-msg', end_of_trace_error_msg]
    if trace_truncated:
        args.append('--trace-truncated')
    args.append(F_PATH)

    postprocess_p = Popen(args, stdout=PIPE, stderr=PIPE, **TEXT_PIPES)
    (postprocess_stdout, postprocess_stderr) = postprocess_p.communicate()
    postprocess_retcode = postprocess_p.returncode
    print('=== postprocess stderr ===', file=sys.stderr)
    print(postprocess_stderr, file=sys.stderr)
    print('===', file=sys.stderr)

    print(postprocess_stdout)
else:
    print('=== gcc stderr ===', file=sys.stderr)
    print(gcc_stderr, file=sys.stderr)
    print('===', file=sys.stderr)
    # compiler error. parse and report gracefully!

    exception_msg = 'unknown compiler error'
    lineno = None
    column = None

    # just report the FIRST line where you can detect a line and column
    # number of the error.
    for line in gcc_stderr.splitlines():
        # can be 'fatal error:' or 'error:' or probably other stuff too.
        m = re.search(FN + r':(\d+):(\d+):.+?(error:.*$)', line)
        if m:
            lineno = int(m.group(1))
            column = int(m.group(2))
            exception_msg = m.group(3).strip()
            break

        # linker errors are usually 'undefined ' something
        # (this code is VERY brittle)
        if 'undefined ' in line:
            parts = line.split(':')
            exception_msg = parts[-1].strip()
            # match something like
            # /home/pgbovine/opt-cpp-backend/./usercode.c:2: undefined reference to `asdf'
            if FN in parts[0]:
                try:
                    lineno = int(parts[1])
                except:
                    pass
            break

    ret = {'code': USER_PROGRAM,
           'trace': [{'event': 'uncaught_exception',
                    'exception_msg': exception_msg,
                    'line': lineno}]}
    print(json.dumps(ret))

