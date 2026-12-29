@echo off
rem golden.bat <dir>: golden Paris with C:\w\<dir>\davros.exe on SmolLM2-135M f16, 1 thread
cd /d C:\w
%1\davros.exe --model models\smollm2.gguf --prompt "What is the capital of France?" --max-tokens 16 --temperature 0 --threads 1 --no-update-check 2>nul > golden-%1.txt
findstr /c:"Paris" golden-%1.txt >nul && (echo golden %1: Paris) || (echo golden %1: FAIL)
