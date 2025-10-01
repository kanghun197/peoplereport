# Snowflake 데이터 엑셀 추출 도구

## 📋 개요
Snowflake 데이터베이스에서 데이터를 조회하고 엑셀 파일로 저장하는 초보자용 파이썬 스크립트입니다.

## 🚀 설치 및 설정

### 1. 필요한 패키지 설치
```bash
pip install -r requirements.txt
```

### 2. Snowflake 연결 정보 설정
1. `snowflake_config_example.py` 파일을 `snowflake_config.py`로 복사
2. 본인의 Snowflake 계정 정보로 수정:
   ```python
   SNOWFLAKE_CONFIG = {
       'user': 'your_username',           # Snowflake 사용자명
       'password': 'your_password',       # Snowflake 비밀번호  
       'account': 'your_account',         # Snowflake 계정명
       'warehouse': 'your_warehouse',     # 웨어하우스명
       'database': 'your_database',       # 데이터베이스명
       'schema': 'your_schema'            # 스키마명
   }
   ```

## 📖 사용법

### 기본 사용법
```bash
python snowflake_to_excel.py
```

### 실행 과정
1. Snowflake에 연결
2. 지정된 쿼리 실행
3. 결과를 엑셀 파일로 저장
4. 파일명: `snowflake_data_YYYYMMDD_HHMMSS.xlsx`

## 🔧 커스터마이징

### 쿼리 변경
`snowflake_to_excel.py` 파일에서 `sql_query` 변수를 수정:

```python
sql_query = """
SELECT 컬럼1, 컬럼2, 컬럼3 
FROM 테이블명 
WHERE 조건
LIMIT 100
"""
```

### 엑셀 파일명 변경
`excel_filename` 변수를 수정:

```python
excel_filename = f"내_데이터_{current_time}.xlsx"
```

## 📁 파일 구조
```
├── snowflake_to_excel.py          # 메인 실행 파일
├── snowflake_config_example.py    # 설정 예시 파일
├── requirements.txt               # 필요한 패키지 목록
└── README_snowflake.md           # 사용 설명서
```

## ⚠️ 주의사항
- Snowflake 계정 정보는 보안상 안전하게 관리하세요
- 대용량 데이터 조회시 LIMIT을 사용하여 메모리 사용량을 제한하세요
- 네트워크 연결이 불안정한 경우 재시도 로직을 추가하세요

## 🆘 문제 해결

### 연결 오류
- Snowflake 계정 정보 확인
- 네트워크 연결 상태 확인
- 방화벽 설정 확인

### 패키지 설치 오류
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 한글 깨짐 현상
- 엑셀 파일은 UTF-8 인코딩으로 저장됩니다
- 한글이 깨지는 경우 엑셀에서 "데이터 > 텍스트/CSV 가져오기" 기능을 사용하세요
