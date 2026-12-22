@ECHO OFF

setlocal
set "SPHINX_STATUS=0"
pushd "%~dp0" || exit /b 1

REM Command file for Sphinx documentation

if not defined SPHINXBUILD set "SPHINXBUILD=sphinx-build"
if exist "%SPHINXBUILD:"=%" set SPHINXBUILD="%SPHINXBUILD:"=%"
set SOURCEDIR=.
set BUILDDIR=_build

%SPHINXBUILD% >NUL 2>NUL
if errorlevel 9009 (
	echo.
	echo.The 'sphinx-build' command was not found. Make sure you have Sphinx
	echo.installed, then set the SPHINXBUILD environment variable to point
	echo.to the full path of the 'sphinx-build' executable. Alternatively you
	echo.may add the Sphinx directory to PATH.
	echo.
	echo.If you don't have Sphinx installed, grab it from
	echo.https://www.sphinx-doc.org/
	popd
	exit /b 1
)

if "%1" == "" goto help

%SPHINXBUILD% -M %1 %SOURCEDIR% %BUILDDIR% %SPHINXOPTS% %O%
set "SPHINX_STATUS=%ERRORLEVEL%"
goto end

:help
%SPHINXBUILD% -M help %SOURCEDIR% %BUILDDIR% %SPHINXOPTS% %O%
set "SPHINX_STATUS=%ERRORLEVEL%"

:end
popd
exit /b %SPHINX_STATUS%
