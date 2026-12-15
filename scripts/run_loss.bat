@echo off
rem So sanh ham mat mat (Siamese MLP) tren hai cach chia.
cd /d "%~dp0.."
call .venv\Scripts\activate
set PYTHONUTF8=1
echo Bat dau: %date% %time% >> reports\log_loss.txt
for %%S in (random cold) do (
  python -m src.siamese_mlp --split %%S --loss ce >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss wce --wce_power 0.25 >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss wce --wce_power 0.5 >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss wce --wce_power 0.75 >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss wce --wce_power 1.0 >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss cb >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss focal --gamma 1 >> reports\log_loss.txt 2>&1
  python -m src.siamese_mlp --split %%S --loss focal --gamma 2 >> reports\log_loss.txt 2>&1
)
python -m src.loss_report >> reports\log_loss.txt 2>&1
echo Ket thuc: %date% %time% >> reports\log_loss.txt
pause
