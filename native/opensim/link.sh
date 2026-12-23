set -eu
root=$PWD
cd tmp
source ../toolchain.sh
if [ "${1:-}" != relink ];then em++ -std=c++20 -O1 -fexceptions -Iopensim-core-4.6 -Iprefix/include -Iprefix/include/simbody -Iopensim-core-4.6/Vendors/lepton/include -c "$root/native.cpp" -o "$root/out/native.o";fi
if [ "${1:-}" = compile ];then exit;fi
em++ "$root/out/native.o" -O1 -fexceptions -o "$root/out/osim.mjs" --no-entry -sMODULARIZE -sEXPORT_ES6 -sALLOW_MEMORY_GROWTH -sSTACK_SIZE=4MB -sINITIAL_MEMORY=67108864 -sEXPORTED_RUNTIME_METHODS=FS,HEAPF64 -Losimbuild -Ladapted -Lprefix/lib adapter.o adapter2.o -lSimTKcommon -lSimTKmath -lSimTKsimbody -lspdlog -losimLepton -losimCommon -losimSimulation -losimActuators lapack/lib/*.a
