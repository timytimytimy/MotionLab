#!/usr/bin/env bash
# Linux x86_64. Run from native/opensim, in a fresh directory, after root npm ci.
set -euo pipefail
mkdir -p tmp out
cd tmp
get(){ test -s "$1" || curl -fLsS --retry 2 -o "$1" "$2"; }
get emsdk.bin https://storage.googleapis.com/webassembly/emscripten-releases-builds/linux/8103ffedfb0c42d231c6af6859a5a1a832260b43/wasm-binaries.tar.xz
get sim.bin https://codeload.github.com/simbody/simbody/tar.gz/refs/tags/Simbody-3.8
get osim.tar.gz https://codeload.github.com/opensim-org/opensim-core/tar.gz/refs/tags/4.6
get spd15.bin https://codeload.github.com/gabime/spdlog/tar.gz/refs/tags/v1.15.3
name=openblas-0.3.26-he2bab3c_14.tar.bz2
get "$name" "https://repo.prefix.dev/emscripten-forge-dev/emscripten-wasm32/$name"
sha256sum -c ../source.sha256
mkdir -p lapack
tar -xf "$name" -C lapack
for d in emsdk.bin sim.bin osim.tar.gz spd15.bin; do tar -xf "$d";done
python -m pip install cmake==4.5.1 ninja==1.13.2 --target buildtools
source ../toolchain.sh
base=(-G Ninja -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INSTALL_PREFIX="$PWD/prefix")
emcmake cmake -S spdlog-1.15.3 -B spdbuild15 "${base[@]}" -DSPDLOG_BUILD_EXAMPLE=OFF
cmake --build spdbuild15 -j4 --target install
sed -i '193i #elif defined(__EMSCRIPTEN__)' simbody*/SimTKcommon/src/ParallelExecutor.cpp
sed -i '240i #elif defined(__EMSCRIPTEN__)\n    return 1;' simbody*/SimTKcommon/src/ParallelExecutor.cpp
emcmake cmake -S simbody-Simbody-3.8 -B simbuild "${base[@]}" -DCMAKE_BUILD_TYPE=Release -DSIMBODY_BUILD_SHARED_LIBS=OFF -DBUILD_VISUALIZER=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_USING_OTHER_LAPACK="$(realpath lapack/lib/*.a)"
cmake --build simbuild -j4 --target install
em++ -Iprefix/include/simbody -O1 -fexceptions -std=c++20 ../smoke.cpp -o smoke.mjs -sENVIRONMENT=node -sALLOW_MEMORY_GROWTH -Lprefix/lib -lSimTKsimbody -lSimTKmath -lSimTKcommon lapack/lib/*.a > smoke.log 2>&1
python ../adapt.py
d=opensim-core-4.6/OpenSim/Simulation
sed -i '/Scholz2015/d' "$d"/{RegisterTypes_osimSimulation.cpp,osimSimulation.h}
mv "$d"/Model/Scholz2015GeometryPath.cpp "$d"/Model/Scholz2015GeometryPath.cpp.excluded
cat >>opensim-core-4.6/CMakeLists.txt <<'END'
foreach(t Common Simulation Actuators)
target_precompile_headers(osim${t} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:<OpenSim/Common/Component.h$<ANGLE-R>>")
endforeach()
END
emcmake cmake "${base[@]}" -S opensim-core-4.6 -B osimbuild -DCMAKE_CXX_FLAGS=-fexceptions -DOPENSIM_C3D_PARSER=None -DBUILD_API_ONLY=ON -DOPENSIM_WITH_CASADI=OFF -DBUILD_TESTING=OFF -DCMAKE_PREFIX_PATH=$PWD/prefix -DCMAKE_FIND_ROOT_PATH=$PWD/prefix -Dspdlog_DIR=$PWD/prefix/lib/cmake/spdlog -DSIMBODY_HOME=$PWD/prefix -DCMAKE_BUILD_TYPE=Release
cmake --build osimbuild --target osimActuators -j4
python ../fixabi.py
cd ..
bash link.sh
cp out/osim.mjs ../../vendor/opensim/osim.mjs
gzip -nc9 out/osim.wasm > ../../vendor/opensim/opensim.wasm.gz
