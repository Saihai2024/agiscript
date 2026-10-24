#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifndef PY4_ROOT_DIR
#define PY4_ROOT_DIR "/home/ubuntu/python4.0"
#endif

int main(int argc, char** argv) {
    // Fast-path version flags before full runtime boot
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("Python 4.0.0\n");
            return 0;
        }
        if (std::strcmp(argv[i], "-VV") == 0) {
            std::printf(
                "Python 4.0.0 (DAXY Python 4.0 Native C++23/JIT, Free-Threading MultiCore, Universal Py2/Py3, Custom-TLS) [GCC %d.%d.%d]\n",
                __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__
            );
            return 0;
        }
        // Stop scanning flags once a script or -c / -m is reached
        if (std::strcmp(argv[i], "-c") == 0 || std::strcmp(argv[i], "-m") == 0 || argv[i][0] != '-') {
            break;
        }
    }

    // Configure PYTHONPATH so py4 runtime is always importable
    std::string py4_root = PY4_ROOT_DIR;
    const char* env_root = std::getenv("PYTHON4_HOME");
    if (env_root && env_root[0] != '\0') {
        py4_root = env_root;
    }

    const char* old_pypath = std::getenv("PYTHONPATH");
    std::string new_pypath = py4_root;
    if (old_pypath && old_pypath[0] != '\0') {
        new_pypath += ":" + std::string(old_pypath);
    }
    setenv("PYTHONPATH", new_pypath.c_str(), 1);

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;

    status = PyConfig_SetBytesArgv(&config, argc, argv);
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }

    status = Py_InitializeFromConfig(&config);
    if (PyStatus_Exception(status)) {
        PyConfig_Clear(&config);
        Py_ExitStatusException(status);
    }
    PyConfig_Clear(&config);

    // Bootstrap py4 runtime and pass CLI control to py4.cli:main()
    PyObject* py4_cli = PyImport_ImportModule("py4.cli");
    if (!py4_cli) {
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }

    PyObject* main_fn = PyObject_GetAttrString(py4_cli, "entry_from_c");
    if (!main_fn) {
        PyErr_Print();
        Py_DECREF(py4_cli);
        Py_FinalizeEx();
        return 1;
    }

    PyObject* res = PyObject_CallNoArgs(main_fn);
    int exit_code = 0;
    if (!res) {
        if (PyErr_ExceptionMatches(PyExc_SystemExit)) {
            PyObject *exc, *val, *tb;
            PyErr_Fetch(&exc, &val, &tb);
            PyErr_NormalizeException(&exc, &val, &tb);
            if (val && PyExceptionInstance_Check(val)) {
                PyObject* code_obj = PyObject_GetAttrString(val, "code");
                if (code_obj) {
                    if (PyLong_Check(code_obj)) {
                        exit_code = static_cast<int>(PyLong_AsLong(code_obj));
                    } else if (code_obj != Py_None) {
                        PyObject_Print(code_obj, stderr, Py_PRINT_RAW);
                        std::fprintf(stderr, "\n");
                        exit_code = 1;
                    }
                    Py_DECREF(code_obj);
                }
            }
            Py_XDECREF(exc);
            Py_XDECREF(val);
            Py_XDECREF(tb);
        } else {
            PyErr_Print();
            exit_code = 1;
        }
    } else {
        if (PyLong_Check(res)) {
            exit_code = static_cast<int>(PyLong_AsLong(res));
        }
        Py_DECREF(res);
    }

    Py_DECREF(main_fn);
    Py_DECREF(py4_cli);

    if (Py_FinalizeEx() < 0) {
        exit_code = 120;
    }
    return exit_code;
}
