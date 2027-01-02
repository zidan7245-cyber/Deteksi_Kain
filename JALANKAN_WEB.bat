@echo off
title Server Web Identifikasi Tekstur Kain (GLCM + KNN)
cd /d D:\proyek_kain
echo Menyalakan server web di http://127.0.0.1:5000 ...
echo Jangan tutup jendela ini selama web digunakan.
echo.
start "" http://127.0.0.1:5000
.\.venv\Scripts\python.exe app_web.py
pause
