#!/bin/zsh
set -e
cd "$(dirname "$0")"

if [[ ! -f "data/travel_spending.csv" ]]; then
  echo "data/travel_spending.csv 파일이 없습니다. CSV를 data 폴더에 넣고 다시 실행하세요."
  read -k 1 "?아무 키나 누르면 종료합니다."
  exit 1
fi

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
