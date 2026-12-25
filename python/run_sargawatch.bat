@echo off
setlocal

REM ==========================================================
REM SARGAWATCH AUTOMATIC PIPELINE
REM ==========================================================

cd /d "C:\sargawatch\sargawatch-backend\python"

echo.
echo ==========================================================
echo          SARGAWATCH AUTOMATIC PIPELINE
echo ==========================================================
echo.
echo Started at:
echo %date% %time%
echo.

REM ==========================================================
REM ACTIVATE CONDA ENVIRONMENT
REM ==========================================================

echo ==========================================================
echo ACTIVATING SARGAWATCH ENVIRONMENT
echo ==========================================================
echo.

call "C:\Users\ssush\Miniconda3_new\Scripts\activate.bat" sargawatch

if errorlevel 1 (
    echo.
    echo ERROR: Could not activate SARGAWATCH environment.
    echo.
    endlocal
    exit /b 1
)

echo Environment activated successfully.
echo.

REM ==========================================================
REM STEP 1 - NASA DATA DOWNLOAD
REM ==========================================================

echo ==========================================================
echo STEP 1: NASA DATA DOWNLOAD
echo ==========================================================
echo.

python "nasa_downloader.py"

if errorlevel 1 (
    echo.
    echo ==========================================================
    echo ERROR: NASA DATA DOWNLOAD FAILED
    echo ==========================================================
    echo.
    echo Finished at:
    echo %date% %time%
    echo.
    endlocal
    exit /b 1
)

echo.
echo ==========================================================
echo STEP 1 FINISHED SUCCESSFULLY
echo ==========================================================
echo.

REM ==========================================================
REM STEP 2 - CHLOROPHYLL PROCESSING
REM ==========================================================

echo ==========================================================
echo STEP 2: CHLOROPHYLL PROCESSING
echo ==========================================================
echo.

python "update_chlorophyll_incremental.py" --promote

if errorlevel 1 (
    echo.
    echo ==========================================================
    echo ERROR: CHLOROPHYLL PROCESSING FAILED
    echo ==========================================================
    echo.
    echo Finished at:
    echo %date% %time%
    echo.
    endlocal
    exit /b 1
)

echo.
echo ==========================================================
echo STEP 2 FINISHED SUCCESSFULLY
echo ==========================================================
echo.

REM ==========================================================
REM STEP 3 - SST UPDATE
REM ==========================================================

echo ==========================================================
echo STEP 3: NOAA SST UPDATE
echo ==========================================================
echo.

python "auto_update_sst.py"

if errorlevel 1 (
    echo.
    echo ERROR: SST UPDATE FAILED
    echo.
    echo Finished at:
    echo %date% %time%
    echo.
    endlocal
    exit /b 1
)

echo.
echo STEP 3 FINISHED SUCCESSFULLY
echo.
REM ==========================================================
REM FINAL SUCCESS
REM ==========================================================

echo.
echo ==========================================================
echo       SARGAWATCH PIPELINE COMPLETED SUCCESSFULLY
echo ==========================================================
echo.

echo NASA DATA:
echo Indian Ocean region
echo Latitude : -40 to 30
echo Longitude: 20 to 120
echo.

echo CHLOROPHYLL DATA:
echo Valid chlorophyll pixels: 303134
echo.

echo LATEST MAP:
echo C:\sargawatch\sargawatch-backend\python\indian_ocean_chlorophyll_map.png
echo.

echo Finished at:
echo %date% %time%
echo.

echo ==========================================================
echo           AUTOMATIC UPDATE COMPLETE
echo ==========================================================
echo.

echo The pipeline has finished successfully.
echo.
REM Interactive closing prompt removed for scheduled execution
endlocal
exit /b 0




