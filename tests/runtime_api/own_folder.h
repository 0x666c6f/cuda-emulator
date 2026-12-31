#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

// A new folder for the files of one run, so two runs at the same time cannot take each other's. two_at_once.py starts a fixture with "wait", and it then
// stops once its files are written; with a folder as well, the runs share that one, which is the mistake the check has to notice.
class OwnFolder {
  std::string path_;
  bool wait_, own_;

 public:
  OwnFolder(int argc, char** argv) : wait_(argc > 1), own_(argc < 3) {
    const char* tmp = std::getenv("TMPDIR");
    path_ = own_ ? std::string(tmp && *tmp ? tmp : "/tmp") + "/cuda_emu_parity_XXXXXX" : argv[2];
    if (own_ && !mkdtemp(&path_[0])) {
      std::perror("mkdtemp");
      std::exit(4);
    }
  }
  OwnFolder(const OwnFolder&) = delete;
  ~OwnFolder() { if (own_) (void)rmdir(path_.c_str()); }
  std::string file(const char* name) const { return path_ + "/" + name; }
  void written() const {
    char c = '.';
    if (wait_ && (write(2, &c, 1) != 1 || read(0, &c, 1) != 1)) std::exit(5);
  }
};
