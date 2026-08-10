@echo off
echo ===================================================
echo Pushing MedVision MRI to GitHub
echo Repository: https://github.com/aashi-garg-7/Medvision-
echo ===================================================

git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Git is not installed or not in PATH.
    echo Please install Git from https://git-scm.com/download/win and run this script again.
    pause
    exit /b 1
)

echo Initializing git repository...
git init

echo Adding files...
git add .

echo Committing changes...
git commit -m "Build MedVision MRI Scan Analysis & Patient Diagnostic Platform"

echo Setting branch to main...
git branch -M main

echo Setting remote URL...
git remote remove origin >nul 2>&1
git remote add origin https://github.com/aashi-garg-7/Medvision-.git

echo Pushing to GitHub...
git push -u origin main

echo ===================================================
echo Done! Project successfully pushed to GitHub.
echo ===================================================
pause
