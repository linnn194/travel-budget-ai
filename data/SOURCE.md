# 데이터 출처

- 자료명: 2025년 국민여행조사 원자료(해외여행)
- 제공처: 한국문화관광연구원 관광지식정보시스템
- 공식 원자료 안내: https://know.tour.go.kr/stat/nRawDataDownloadDis19Re.do
- 공개 다운로드: https://github.com/linnn194/travel-budget-ai/releases/tag/v1.0.0
- 첨부 파일: `2025.SAV` (분석에 사용), `2025.xlsx` (원본 Excel 자료)
- 본 프로젝트의 예측 대상: `O_TRA1_ONE_COST` 등 여행별 1인 지출 변수(원화)

제공처에 공개 재배포 가능 여부를 확인한 뒤 원자료를 GitHub Release 자산으로 공개했습니다. 일반 코드 파일과 분리해 유지하며 `.gitignore`는 내려받은 원자료와 학습 모델 파일이 Git 변경 사항에 들어오지 않도록 합니다. 실행에는 `.SAV` 파일을 `data/raw/2025년 국민여행조사 원자료(해외여행).SAV`로 저장하면 됩니다.
