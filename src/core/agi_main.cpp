#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/prctl.h>
#include <unistd.h>
#include <vector>

#ifndef AGI_ROOT_DIR
#define AGI_ROOT_DIR "/home/ubuntu/agiscript"
#endif

static void protect_daemon_comm(int argc, char** argv, const std::string& prog) {
    // Prevent earlyoom --prefer '^(agi|...)$' from killing long-running AGI Script daemons
    // whose default kernel comm would be bare "agi".
    std::string target_comm;
    const char* env_comm = std::getenv("AGI_COMM");
    if (env_comm && env_comm[0] != '\0') {
        target_comm = env_comm;
    } else if (prog == "agi") {
        std::string suffix = "runtime";
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
                std::string mod(argv[i + 1]);
                auto dot = mod.rfind('.');
                suffix = (dot != std::string::npos) ? mod.substr(dot + 1) : mod;
                break;
            }
            if (std::strcmp(argv[i], "-c") == 0) {
                suffix = "exec";
                break;
            }
            if (argv[i][0] != '-') {
                suffix = std::filesystem::path(argv[i]).stem().string();
                break;
            }
        }
        target_comm = "agi-" + suffix;
    }
    if (!target_comm.empty()) {
        if (target_comm.size() > 15) {
            target_comm.resize(15);
        }
        prctl(PR_SET_NAME, target_comm.c_str(), 0, 0, 0);
    }
}

int main(int argc, char** argv) {
    // Invoked through the legacy python4 / python4.0 links: keep the old version banner.
    const std::string prog = std::filesystem::path(argv[0]).filename().string();
    const bool legacy = prog.rfind("python4", 0) == 0 || prog.rfind("python5", 0) == 0;
    const char* name = legacy ? "Python" : "AGI Script";
    // Fast-path version flags before full runtime boot
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
            std::printf("%s 5.1.0\n", name);
            return 0;
        }
        if (std::strcmp(argv[i], "-VV") == 0) {
            std::printf(
                "%s 5.1.0 (DAXY AGI Script Native C++23/JIT, Loop-Leap, Free-Threading MultiCore, Universal Py2/Py3, Custom-TLS, Brain 1.0 Inference) [GCC %d.%d.%d]\n",
                name,
                __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__
            );
            return 0;
        }
        // Stop scanning flags once a script or -c / -m is reached
        if (std::strcmp(argv[i], "-c") == 0 || std::strcmp(argv[i], "-m") == 0 || argv[i][0] != '-') {
            break;
        }
    }

    protect_daemon_comm(argc, argv, prog);

    // Configure AGI root directory
    std::string agi_root = AGI_ROOT_DIR;
    const char* env_root = std::getenv("AGI_HOME");
    if (!env_root || env_root[0] == '\0') env_root = std::getenv("PYTHON4_HOME");
    if (env_root && env_root[0] != '\0') {
        agi_root = env_root;
    }

    // Fast-path: execute .agib bytecode directly via pure-native agi-run (zero libpython startup)
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-c") == 0 || std::strcmp(argv[i], "-m") == 0 ||
            std::strcmp(argv[i], "--compile-binary") == 0 || std::strcmp(argv[i], "--compile-native") == 0 ||
            std::strcmp(argv[i], "--strict-native") == 0) {
            break;
        }
        if (std::strcmp(argv[i], "--sandbox") == 0 || std::strcmp(argv[i], "--bench") == 0) {
            ++i;
            continue;
        }
        if (argv[i][0] != '-') {
            std::string arg_s(argv[i]);
            if (arg_s.size() > 5 && arg_s.compare(arg_s.size() - 5, 5, ".agib") == 0) {
                std::string runner = agi_root + "/bin/agi-run";
                std::error_code ec;
                if (!std::filesystem::exists(runner, ec) || ec) {
                    std::fprintf(stderr, "agi: pure-native runner not found: %s\n", runner.c_str());
                    return 1;
                }
                std::vector<char*> exec_args;
                exec_args.push_back(const_cast<char*>(runner.c_str()));
                for (int j = 1; j < argc; ++j) exec_args.push_back(argv[j]);
                exec_args.push_back(nullptr);
                execv(runner.c_str(), exec_args.data());
                std::perror("agi: failed to exec agi-run");
                return 1;
            }
            break;
        }
    }

    const char* old_pypath = std::getenv("PYTHONPATH");
    std::string new_pypath = agi_root;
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

    // Bootstrap the agiscript runtime and pass CLI control to agiscript.cli:main()
    PyObject* agi_cli = PyImport_ImportModule("agiscript.cli");
    if (!agi_cli) {
        PyErr_Print();
        Py_FinalizeEx();
        return 1;
    }

    PyObject* main_fn = PyObject_GetAttrString(agi_cli, "entry_from_c");
    if (!main_fn) {
        PyErr_Print();
        Py_DECREF(agi_cli);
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
    Py_DECREF(agi_cli);

    if (Py_FinalizeEx() < 0) {
        exit_code = 120;
    }
    return exit_code;
}
