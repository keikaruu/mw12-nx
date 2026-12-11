export MSYSTEM=CLANG64
export USERPROFILE="${USERPROFILE:-$(cygpath -w "$HOME")}"  # MSYS2 needs a Windows home: the current user's
export HOMEDRIVE="${USERPROFILE:0:2}" HOMEPATH="${USERPROFILE:2}"
export PATH=/clang64/bin:/ucrt64/bin:/usr/bin:$PATH
export DEVKITPRO=/e/devkitPro
export RUSTUP_HOME=E:/Tools/rust/rustup CARGO_HOME=E:/Tools/rust/cargo
export RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-gnu
export MESA_SWITCH_RUSTC=/e/Tools/rust/cargo/bin/rustc.exe
export LIBCLANG_PATH=E:/msys64/clang64/bin
export ALLOW_DIRTY=1
export MESON=/clang64/bin/meson PYTHON=/clang64/bin/python NINJA=/clang64/bin/ninja
cd /e/Tools/mesa-switch
time ./build-unified.sh
