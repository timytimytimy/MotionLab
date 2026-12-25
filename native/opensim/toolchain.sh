export PATH="$PWD/buildtools/cmake/data/bin:$PWD/buildtools/bin:$PWD/install/emscripten:$PATH"
echo "LLVM_ROOT='$PWD/install/bin'
BINARYEN_ROOT='$PWD/install'
NODE_JS='$(which node)'" > .emscripten
export EM_CONFIG="$PWD/.emscripten"
