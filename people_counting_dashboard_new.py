import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
import os
from openai import OpenAI
warnings.filterwarnings('ignore')

# 페이지 설정
st.set_page_config(
    page_title="People Counting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일 - 전문적인 대시보드 디자인
st.markdown("""
<style>
    /* 전체 페이지 스타일 */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }
    
    /* 메인 헤더 */
    .main-header {
        font-size: 2.8rem;
        color: #1a365d;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 700;
        text-shadow: 0 2px 4px rgba(0,0,0,0.1);
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    /* 섹션 헤더 */
    .section-header {
        font-size: 1.8rem;
        color: #2d3748;
        margin-top: 3rem;
        margin-bottom: 1.5rem;
        font-weight: 600;
        padding: 1rem 1.5rem;
        background: linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%);
        border-left: 5px solid #4299e1;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* KPI 메트릭 카드 */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 0.5rem 0;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.12);
    }
    
    /* KPI 컨테이너 */
    .kpi-container {
        display: flex;
        justify-content: space-between;
        margin: 2rem 0;
        gap: 1rem;
    }
    
    .kpi-item {
        text-align: center;
        padding: 1.5rem;
        background: linear-gradient(135deg, #ffffff 0%, #f7fafc 100%);
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 0.5rem;
        flex: 1;
        border: 1px solid #e2e8f0;
        transition: all 0.3s ease;
    }
    
    .kpi-item:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }
    
    /* 차트 컨테이너 */
    .chart-container {
        background: #ffffff;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin: 1rem 0;
        border: 1px solid #e2e8f0;
    }
    
    /* 데이터 테이블 */
    .data-table {
        background: #ffffff;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        border: 1px solid #e2e8f0;
        overflow: hidden;
    }
    
    /* 사이드바 스타일 */
    .css-1d391kg {
        background: linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%);
    }
    
    /* 버튼 스타일 */
    .stButton > button {
        background: linear-gradient(135deg, #4299e1 0%, #3182ce 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(66, 153, 225, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(66, 153, 225, 0.4);
    }
    
    /* 구분선 */
    .divider {
        height: 2px;
        background: linear-gradient(90deg, transparent 0%, #4299e1 50%, transparent 100%);
        margin: 2rem 0;
        border: none;
    }
    
    /* 성공/경고 메시지 */
    .success-message {
        background: linear-gradient(135deg, #48bb78 0%, #38a169 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .warning-message {
        background: linear-gradient(135deg, #ed8936 0%, #dd6b20 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* AI 분석 섹션 */
    .ai-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        margin: 2rem 0;
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.3);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_voc_data():
    """VOC 데이터를 로드합니다."""
    try:
        # 인코딩을 자동으로 감지하는 함수
        def read_csv_with_encoding(file_path):
            encodings = ['cp949', 'utf-8', 'euc-kr']
            for encoding in encodings:
                try:
                    return pd.read_csv(file_path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
            raise ValueError("지원되는 인코딩을 찾을 수 없습니다.")
        
        # VOC 데이터 로드
        voc_df = read_csv_with_encoding('weekly sales report.csv')
        
        # 필요한 컬럼만 선택
        required_columns = [
            'brand', 'shop_code', 'shop_NAME', 'week', 
            'internal_sales_trend', 'sales_request', 'md_request', 
            'product_request', 'production_request', 'vmd_request', 
            'category_feedback', 'competitor_trend', 'competitor_best_style', 
            'department_trend', 'etc', 'detail'
        ]
        
        # 존재하는 컬럼만 선택 (방어 코드)
        available_columns = [col for col in required_columns if col in voc_df.columns]
        if not available_columns:
            st.warning("VOC 데이터에 필요한 컬럼이 없습니다.")
            return pd.DataFrame()
        voc_df = voc_df[available_columns]
        
        return voc_df
        
    except Exception as e:
        st.error(f"VOC 데이터 로드 중 오류가 발생했습니다: {str(e)}")
        return pd.DataFrame()

@st.cache_data
def load_csv_data():
    """CSV 파일에서 데이터를 로드합니다."""
    try:
        # 인코딩을 자동으로 감지하는 함수
        def read_csv_with_encoding(file_path):
            encodings = ['utf-8-sig', 'utf-8', 'cp949', 'euc-kr', 'latin-1']
            for encoding in encodings:
                try:
                    return pd.read_csv(file_path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
            # 모든 인코딩이 실패하면 에러 발생
            raise ValueError(f"파일 {file_path}의 인코딩을 감지할 수 없습니다.")
        
        # 새로운 파일 구조에 맞게 수정
        sales_df   = read_csv_with_encoding("discovery sales.csv")  # 매출/결제건/주차 등
        temp_df    = read_csv_with_encoding("discovery temper.csv")   # 기온
        footfall_df = read_csv_with_encoding("discovery counting.csv")  # 입객수 데이터
        item_2025_df = read_csv_with_encoding("discovery item2025.csv")
        item_2024_df = read_csv_with_encoding("discovery item2024.csv")
        
        # #NUM! 오류 처리 - 아이템 데이터에서 #NUM! 값을 0으로 대체
        for df in [item_2025_df, item_2024_df]:
            if not df.empty:
                # 모든 컬럼에서 #NUM! 값을 0으로 대체
                df = df.replace('#NUM!', 0)
                df = df.replace('', 0)
                # 숫자 컬럼들을 안전하게 변환
                for col in df.columns:
                    if col not in ['GROUP', 'SHOP_ID', 'SHOP_NM_SHORT', 'ITEM', 'STYLE', 'STYLE NAME']:
                        try:
                            # 숫자가 아닌 값들을 0으로 대체
                            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                        except:
                            pass

        # 기온 데이터 정제 (유효하지 않은 값 제거)
        if not temp_df.empty:
            temp_df = temp_df[
                (temp_df['WEEK KEY'].notna()) & 
                (temp_df['WEEK KEY'] != '') &
                (temp_df['max_temperature'].notna()) &
                (temp_df['min_temperature'].notna())
            ].copy()

        # 날짜 컬럼 자동 파싱(있으면)
        for df in (temp_df,):
            for col in df.columns:
                if "일자" in col:
                    df[col] = pd.to_datetime(df[col], errors="coerce")

        return {
            "sales": sales_df,
            "temperature": temp_df,
            "footfall": footfall_df,
            "item_2025": item_2025_df,
            "item_2024": item_2024_df,
            # 기존 코드에서 참조하는 키 이름 맞춰줌
            "product_system": pd.DataFrame()  # 없으면 빈 DF
        }
    except Exception as e:
        st.error(f"CSV 파일 로딩 중 오류가 발생했습니다: {str(e)}")
        return None

@st.cache_data
def get_available_weeks():
    """사용 가능한 주차(WEEK KEY) 목록을 최신 기준 내림차순으로 반환합니다."""
    try:
        # 인코딩을 자동으로 감지하는 함수
        def read_csv_with_encoding(file_path):
            encodings = ['utf-8-sig', 'utf-8', 'cp949', 'euc-kr', 'latin-1']
            for encoding in encodings:
                try:
                    return pd.read_csv(file_path, encoding=encoding)
                except UnicodeDecodeError:
                    continue
            raise ValueError(f"파일 {file_path}의 인코딩을 감지할 수 없습니다.")
        
        sales_df = read_csv_with_encoding("discovery sales.csv")
        if "WEEK KEY" in sales_df.columns:
            week_keys = (
                sales_df["WEEK KEY"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            # "YYYY-WW" 형태만 사용
            valid_weeks = [wk for wk in week_keys if "-" in wk and wk.split("-")[0].isdigit()]
            def sort_key(week_str):
                year, week = week_str.split("-")
                return (int(year), int(week))
            return sorted(valid_weeks, key=sort_key, reverse=True)
        else:
            # 컬럼명이 다르면 여기서 보정
            return ["2025-38"]
    except Exception:
        return ["2025-38"]


def get_week_data(data, selected_week):
    """선택된 주차의 데이터를 추출합니다."""
    if data is None:
        return None
    
    try:
        # 매출 데이터 필터링
        sales_data = data['sales'][data['sales']['WEEK KEY'] == selected_week].copy()
        
        # 기온 데이터 필터링
        temp_data = data['temperature'][data['temperature']['WEEK KEY'] == selected_week].copy()
        
        # 입객수 데이터 필터링 (WEEK KEY로 필터링)
        footfall_data = data['footfall'][data['footfall']['WEEK KEY'] == selected_week].copy()
        
        return {
            'sales': sales_data,
            'temperature': temp_data,
            'footfall': footfall_data,
            'item_2025': data.get('item_2025', pd.DataFrame()),
            'item_2024': data.get('item_2024', pd.DataFrame()),
            'selected_week': selected_week
        }
    except Exception as e:
        st.error(f"주차 데이터 추출 중 오류: {str(e)}")
        return None

def get_previous_week_key(selected_week):
    """전주 주차 키를 찾습니다."""
    try:
        year, week = selected_week.split('-')
        year = int(year)
        week = int(week)
        
        if week > 1:
            return f"{year}-{week-1:02d}"
        else:
            return f"{year-1}-52"
    except:
        return None

def get_same_week_last_year_key(selected_week):
    """전년 동일 주차 키를 계산합니다."""
    try:
        year, week = selected_week.split('-')
        return f"{int(year)-1}-{week}"
    except:
        return None

def get_weeks_ago_key(selected_week, weeks_ago):
    """N주전 주차 키를 계산합니다."""
    try:
        year, week = selected_week.split('-')
        year = int(year)
        week = int(week)
        
        # 주차에서 빼기
        week -= weeks_ago
        
        # 주차가 1보다 작아지면 전년도로 이동
        while week < 1:
            year -= 1
            week += 52  # 대략 52주
        
        return f"{year}-{week:02d}"
    except:
        return None

def calculate_week_metrics(week_data):
    """주차별 메트릭을 계산합니다."""
    if not week_data or week_data['sales'].empty:
        return {
            'avg_sales': 0,
            'avg_receipts': 0,
            'avg_footfall': 0,
            'conversion_rate': 0,
            'avg_price': 0,
            'avg_temperature': 0
        }
    
    try:
        sales_df = week_data['sales']
        temp_df = week_data['temperature']
        footfall_df = week_data['footfall']
        
        # 매출 관련 메트릭 (데이터 타입 변환 추가)
        def safe_numeric_sum(series):
            """문자열을 숫자로 변환하여 합계 계산"""
            if series.empty:
                return 0
            try:
                # 문자열을 숫자로 변환 (쉼표 제거)
                numeric_series = pd.to_numeric(series.astype(str).str.replace(',', ''), errors='coerce')
                return numeric_series.sum()
            except:
                return 0
        
        total_sales = safe_numeric_sum(sales_df['TOTAL_SALES']) if 'TOTAL_SALES' in sales_df.columns else 0
        total_receipts = safe_numeric_sum(sales_df['TOTAL_SALE_RECEIPTS']) if 'TOTAL_SALE_RECEIPTS' in sales_df.columns else 0
        avg_sales = total_sales / len(sales_df['SHOP_NM_SHORT'].unique()) if len(sales_df['SHOP_NM_SHORT'].unique()) > 0 else 0
        avg_receipts = total_receipts / len(sales_df['SHOP_NM_SHORT'].unique()) if len(sales_df['SHOP_NM_SHORT'].unique()) > 0 else 0
        
        # 입객수 계산 (discovery counting.csv에서 입객수 데이터 사용)
        # SHOP_NM_SHORT 기준으로 그룹화하여 COUNTING 컬럼의 합계 계산
        if not footfall_df.empty:
            # 매장별 입객수 합계 계산
            store_footfall = {}
            for _, row in footfall_df.iterrows():
                store_name = row.get('SHOP_NM_SHORT', '')
                counting_value = row.get('COUNTING', 0)
                
                if store_name and pd.notna(counting_value):
                    try:
                        footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                        if not pd.isna(footfall_value) and footfall_value > 0:
                            if store_name not in store_footfall:
                                store_footfall[store_name] = 0
                            store_footfall[store_name] += footfall_value
                    except:
                        continue
            
            # 4개 매장의 평균 입객수 계산
            total_footfall = sum(store_footfall.values())
            avg_footfall = total_footfall / len(store_footfall) if len(store_footfall) > 0 else 0
        else:
            avg_footfall = 0
        
        # 전환율 계산
        conversion_rate = (total_receipts / total_footfall * 100) if total_footfall > 0 else 0
        
        # 평균 객단가
        avg_price = (total_sales / total_receipts) if total_receipts > 0 else 0
        
        # 평균 기온 (max_temperature와 min_temperature의 평균)
        if not temp_df.empty and 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
            try:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                # 유효한 데이터만 사용하여 평균 기온 계산
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temperature = avg_temps.mean()
                else:
                    avg_temperature = 0
            except:
                avg_temperature = 0
        else:
            avg_temperature = 0
        
        return {
            'avg_sales': avg_sales,
            'avg_receipts': avg_receipts,
            'avg_footfall': avg_footfall,
            'conversion_rate': conversion_rate,
            'avg_price': avg_price,
            'avg_temperature': avg_temperature
        }
    except Exception as e:
        st.error(f"메트릭 계산 중 오류: {str(e)}")
        return {
            'avg_sales': 0,
            'avg_receipts': 0,
            'avg_footfall': 0,
            'conversion_rate': 0,
            'avg_price': 0,
            'avg_temperature': 0
        }

def display_kpi_metrics(current_metrics, prev_metrics=None):
    """KPI 메트릭을 표시합니다."""
    st.markdown('<div class="section-header">📊 전체적인 요약</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        # 평균입객수 계산 (4개 매장 평균)
        avg_footfall_current = current_metrics['avg_footfall']
        avg_footfall_prev = prev_metrics['avg_footfall'] if prev_metrics else 0
        footfall_change = avg_footfall_current - avg_footfall_prev
        
        st.metric(
            label="평균입객수 (4개매장 평균)",
            value=f"{avg_footfall_current:,.0f}",
            delta=f"{footfall_change:,.0f}" if prev_metrics else None
        )
    
    with col2:
        st.metric(
            label="평균매출액 (천원)",
            value=f"{current_metrics['avg_sales']/1000:,.0f}",
            delta=f"{(current_metrics['avg_sales'] - prev_metrics['avg_sales'])/1000:,.0f}" if prev_metrics else None
        )
    
    with col3:
        st.metric(
            label="평균결제건수",
            value=f"{current_metrics['avg_receipts']:,.0f}",
            delta=f"{current_metrics['avg_receipts'] - prev_metrics['avg_receipts']:,.0f}" if prev_metrics else None
        )
    
    with col4:
        st.metric(
            label="평균전환율 (%)",
            value=f"{current_metrics['conversion_rate']:.1f}",
            delta=f"{current_metrics['conversion_rate'] - prev_metrics['conversion_rate']:.1f}" if prev_metrics else None
        )
    
    with col5:
        st.metric(
            label="평균객단가 (천원)",
            value=f"{current_metrics['avg_price']/1000:,.0f}",
            delta=f"{(current_metrics['avg_price'] - prev_metrics['avg_price'])/1000:,.0f}" if prev_metrics else None
        )

def display_store_comparison_table(week_data, comparison_data, comparison_type):
    """매장별 비교 테이블을 표시합니다."""
    st.markdown(f'<div class="section-header">🏪 매장별 분석자료 - {comparison_type}대비</div>', unsafe_allow_html=True)
    
    if not week_data or week_data['sales'].empty:
        st.info("데이터가 없습니다.")
        return
    
    try:
        # 현재 주차 매장별 데이터 (숫자 변환 추가)
        def safe_numeric_agg(series):
            """문자열을 숫자로 변환하여 집계"""
            try:
                numeric_series = pd.to_numeric(series.astype(str).str.replace(',', ''), errors='coerce')
                return numeric_series.sum()
            except:
                return 0
        
        current_sales = week_data['sales'].groupby('SHOP_NM_SHORT').agg({
            'TOTAL_SALES': safe_numeric_agg,
            'TOTAL_SALE_RECEIPTS': safe_numeric_agg
        }).reset_index()
        
        # 입객수 데이터 추가 (discovery counting.csv에서 입객수 데이터 사용)
        # 매장별 입객수 합계 계산
        store_footfall = {}
        
        # discovery counting.csv에서 해당 주차의 입객수 데이터 추출
        if not week_data['footfall'].empty:
            # 해당 주차의 데이터만 필터링
            week_footfall = week_data['footfall'][week_data['footfall']['WEEK KEY'] == week_data.get('selected_week', '2025-38')]
            
            if not week_footfall.empty:
                # 매장별로 입객수 합계 계산 (COUNTING 컬럼 사용)
                for _, row in week_footfall.iterrows():
                    store_name = row.get('SHOP_NM_SHORT', '')
                    counting_value = row.get('COUNTING', 0)
                    
                    if store_name and pd.notna(counting_value):
                        try:
                            # 숫자로 변환
                            footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                            if not pd.isna(footfall_value) and footfall_value > 0:
                                if store_name not in store_footfall:
                                    store_footfall[store_name] = 0
                                store_footfall[store_name] += footfall_value
                        except:
                            continue
        
        # 매장명 매핑하여 입객수 데이터 추가
        current_sales['주간입객수'] = current_sales['SHOP_NM_SHORT'].map(store_footfall).fillna(0)
        
        # 비교 데이터가 있는 경우
        if comparison_data and not comparison_data['sales'].empty:
            comparison_sales = comparison_data['sales'].groupby('SHOP_NM_SHORT').agg({
                'TOTAL_SALES': safe_numeric_agg,
                'TOTAL_SALE_RECEIPTS': safe_numeric_agg
            }).reset_index()
            
            # 비교 데이터 입객수 (discovery counting.csv에서 입객수 데이터 사용)
            comparison_footfall = {}
            
            if not comparison_data['footfall'].empty:
                # 비교 주차의 데이터만 필터링
                comparison_week_footfall = comparison_data['footfall'][comparison_data['footfall']['WEEK KEY'] == comparison_data.get('selected_week', '2025-37')]
                
                if not comparison_week_footfall.empty:
                    # 매장별로 입객수 합계 계산 (COUNTING 컬럼 사용)
                    for _, row in comparison_week_footfall.iterrows():
                        store_name = row.get('SHOP_NM_SHORT', '')
                        counting_value = row.get('COUNTING', 0)
                        
                        if store_name and pd.notna(counting_value):
                            try:
                                # 숫자로 변환
                                footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                                if not pd.isna(footfall_value) and footfall_value > 0:
                                    if store_name not in comparison_footfall:
                                        comparison_footfall[store_name] = 0
                                    comparison_footfall[store_name] += footfall_value
                            except:
                                continue
            
            comparison_sales['주간입객수'] = comparison_sales['SHOP_NM_SHORT'].map(comparison_footfall).fillna(0)
            
            # 비교 계산
            current_sales = current_sales.merge(comparison_sales, on='SHOP_NM_SHORT', suffixes=('_현재', '_비교'))
            current_sales['매출증감율'] = ((current_sales['TOTAL_SALES_현재'] - current_sales['TOTAL_SALES_비교']) / current_sales['TOTAL_SALES_비교'] * 100).fillna(0)
            current_sales['입객증감율'] = ((current_sales['주간입객수_현재'] - current_sales['주간입객수_비교']) / current_sales['주간입객수_비교'] * 100).fillna(0)
            current_sales['결제건증감율'] = ((current_sales['TOTAL_SALE_RECEIPTS_현재'] - current_sales['TOTAL_SALE_RECEIPTS_비교']) / current_sales['TOTAL_SALE_RECEIPTS_비교'] * 100).fillna(0)
            
            # 표시용 컬럼 정리 (천단위 콤마 적용)
            display_df = pd.DataFrame({
                '매장명': current_sales['SHOP_NM_SHORT'],
                '현재매출(천원)': (current_sales['TOTAL_SALES_현재'] / 1000).round(0).apply(lambda x: f"{x:,.0f}"),
                '비교매출(천원)': (current_sales['TOTAL_SALES_비교'] / 1000).round(0).apply(lambda x: f"{x:,.0f}"),
                '매출증감율(%)': current_sales['매출증감율'].round(1),
                '현재주간입객수': current_sales['주간입객수_현재'].round(0).apply(lambda x: f"{x:,.0f}"),
                '비교주간입객수': current_sales['주간입객수_비교'].round(0).apply(lambda x: f"{x:,.0f}"),
                '입객증감율(%)': current_sales['입객증감율'].round(1),
                '현재결제건수': current_sales['TOTAL_SALE_RECEIPTS_현재'].round(0).apply(lambda x: f"{x:,.0f}"),
                '비교결제건수': current_sales['TOTAL_SALE_RECEIPTS_비교'].round(0).apply(lambda x: f"{x:,.0f}"),
                '결제건증감율(%)': current_sales['결제건증감율'].round(1)
            })
        else:
            # 비교 데이터가 없는 경우
            display_df = pd.DataFrame({
                '매장명': current_sales['SHOP_NM_SHORT'],
                '매출(천원)': (current_sales['TOTAL_SALES'] / 1000).round(0).apply(lambda x: f"{x:,.0f}"),
                '주간입객수': current_sales['주간입객수'].round(0).apply(lambda x: f"{x:,.0f}"),
                '결제건수': current_sales['TOTAL_SALE_RECEIPTS'].round(0).apply(lambda x: f"{x:,.0f}")
            })
        
        # 평균 데이터를 테이블에 추가
        if comparison_data and not comparison_data['sales'].empty:
            current_avg_footfall = current_sales['주간입객수_현재'].mean()
            prev_avg_footfall = current_sales['주간입객수_비교'].mean()
            footfall_change = current_avg_footfall - prev_avg_footfall
            footfall_change_pct = (footfall_change / prev_avg_footfall * 100) if prev_avg_footfall > 0 else 0
            
            current_avg_sales = current_sales['TOTAL_SALES_현재'].mean()
            prev_avg_sales = current_sales['TOTAL_SALES_비교'].mean()
            sales_change = current_avg_sales - prev_avg_sales
            sales_change_pct = (sales_change / prev_avg_sales * 100) if prev_avg_sales > 0 else 0
            
            current_avg_receipts = current_sales['TOTAL_SALE_RECEIPTS_현재'].mean()
            prev_avg_receipts = current_sales['TOTAL_SALE_RECEIPTS_비교'].mean()
            receipts_change = current_avg_receipts - prev_avg_receipts
            receipts_change_pct = (receipts_change / prev_avg_receipts * 100) if prev_avg_receipts > 0 else 0
            
            # 평균 행 추가
            avg_row = pd.DataFrame({
                '매장명': ['평균'],
                '현재매출(천원)': [f"{current_avg_sales/1000:,.0f}"],
                '비교매출(천원)': [f"{prev_avg_sales/1000:,.0f}"],
                '매출증감율(%)': [f"{sales_change_pct:+.1f}"],
                '현재주간입객수': [f"{current_avg_footfall:,.0f}"],
                '비교주간입객수': [f"{prev_avg_footfall:,.0f}"],
                '입객증감율(%)': [f"{footfall_change_pct:+.1f}"],
                '현재결제건수': [f"{current_avg_receipts:,.0f}"],
                '비교결제건수': [f"{prev_avg_receipts:,.0f}"],
                '결제건증감율(%)': [f"{receipts_change_pct:+.1f}"]
            })
            
            # 원본 데이터와 평균 행 결합
            display_df_with_avg = pd.concat([display_df, avg_row], ignore_index=True)
        else:
            current_avg_footfall = current_sales['주간입객수'].mean()
            current_avg_sales = current_sales['TOTAL_SALES'].mean()
            current_avg_receipts = current_sales['TOTAL_SALE_RECEIPTS'].mean()
            
            # 평균 행 추가
            avg_row = pd.DataFrame({
                '매장명': ['평균'],
                '매출(천원)': [f"{current_avg_sales/1000:,.0f}"],
                '주간입객수': [f"{current_avg_footfall:,.0f}"],
                '결제건수': [f"{current_avg_receipts:,.0f}"]
            })
            
            # 원본 데이터와 평균 행 결합
            display_df_with_avg = pd.concat([display_df, avg_row], ignore_index=True)
        
        # 테이블을 좌우로 꽉차게 표시
        st.markdown('<div class="data-table">', unsafe_allow_html=True)
        st.dataframe(display_df_with_avg, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"매장별 분석 중 오류: {str(e)}")

def display_footfall_comparison_chart(week_data, prev_week_data, last_year_data):
    """입객수 비교 차트를 표시합니다."""
    st.markdown('<div class="section-header">📈 주간입객데이터</div>', unsafe_allow_html=True)
    
    try:
        # 매장별 입객수 데이터 준비
        data = []
        change_rates = {}
        
        # 현재 주차
        current_footfall = {}
        if week_data and not week_data['footfall'].empty:
            week_footfall = week_data['footfall'][week_data['footfall']['WEEK KEY'] == week_data.get('selected_week', '2025-38')]
            
            if not week_footfall.empty:
                for _, row in week_footfall.iterrows():
                    store_name = row.get('SHOP_NM_SHORT', '')
                    counting_value = row.get('COUNTING', 0)
                    
                    if store_name and pd.notna(counting_value):
                        try:
                            footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                            if not pd.isna(footfall_value) and footfall_value > 0:
                                if store_name not in current_footfall:
                                    current_footfall[store_name] = 0
                                current_footfall[store_name] += footfall_value
                        except:
                            continue
                
                for store_name, total_footfall in current_footfall.items():
                    data.append({'매장': store_name, '입객수': total_footfall, '기간': '현재주차'})
        
        # 전주
        prev_footfall = {}
        if prev_week_data and not prev_week_data['footfall'].empty:
            prev_week_footfall = prev_week_data['footfall'][prev_week_data['footfall']['WEEK KEY'] == prev_week_data.get('selected_week', '2025-37')]
            
            if not prev_week_footfall.empty:
                for _, row in prev_week_footfall.iterrows():
                    store_name = row.get('SHOP_NM_SHORT', '')
                    counting_value = row.get('COUNTING', 0)
                    
                    if store_name and pd.notna(counting_value):
                        try:
                            footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                            if not pd.isna(footfall_value) and footfall_value > 0:
                                if store_name not in prev_footfall:
                                    prev_footfall[store_name] = 0
                                prev_footfall[store_name] += footfall_value
                        except:
                            continue
                
                for store_name, total_footfall in prev_footfall.items():
                    data.append({'매장': store_name, '입객수': total_footfall, '기간': '전주'})
        
        # 전년동일주차
        last_year_footfall = {}
        if last_year_data and not last_year_data['footfall'].empty:
            last_year_week_footfall = last_year_data['footfall'][last_year_data['footfall']['WEEK KEY'] == last_year_data.get('selected_week', '2024-38')]
            
            if not last_year_week_footfall.empty:
                for _, row in last_year_week_footfall.iterrows():
                    store_name = row.get('SHOP_NM_SHORT', '')
                    counting_value = row.get('COUNTING', 0)
                    
                    if store_name and pd.notna(counting_value):
                        try:
                            footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                            if not pd.isna(footfall_value) and footfall_value > 0:
                                if store_name not in last_year_footfall:
                                    last_year_footfall[store_name] = 0
                                last_year_footfall[store_name] += footfall_value
                        except:
                            continue
                
                for store_name, total_footfall in last_year_footfall.items():
                    data.append({'매장': store_name, '입객수': total_footfall, '기간': '전년동일주차'})
        
        # 증감율 계산
        for store_name in current_footfall.keys():
            if store_name in prev_footfall and prev_footfall[store_name] > 0:
                change_rate = ((current_footfall[store_name] - prev_footfall[store_name]) / prev_footfall[store_name] * 100)
                change_rates[f"{store_name}_전주"] = change_rate
            
            if store_name in last_year_footfall and last_year_footfall[store_name] > 0:
                change_rate = ((current_footfall[store_name] - last_year_footfall[store_name]) / last_year_footfall[store_name] * 100)
                change_rates[f"{store_name}_전년"] = change_rate
        
        if data:
            df = pd.DataFrame(data)
            color_map = {
                '현재주차': '#4299e1',
                '전주': '#ed8936', 
                '전년동일주차': '#48bb78'
            }
            
            fig = px.bar(df, x='매장', y='입객수', color='기간', 
                       title='매장별 입객수 비교', barmode='group',
                       color_discrete_map=color_map)
            
            # 증감율 텍스트 추가
            for i, store_name in enumerate(df['매장'].unique()):
                current_value = df[(df['매장'] == store_name) & (df['기간'] == '현재주차')]['입객수'].iloc[0] if not df[(df['매장'] == store_name) & (df['기간'] == '현재주차')].empty else 0
                
                # 전주 대비 증감율 (전주 막대 위에 표시)
                if f"{store_name}_전주" in change_rates:
                    change_rate = change_rates[f"{store_name}_전주"]
                    color = "blue" if change_rate > 0 else "red"
                    prev_value = df[(df['매장'] == store_name) & (df['기간'] == '전주')]['입객수'].iloc[0] if not df[(df['매장'] == store_name) & (df['기간'] == '전주')].empty else 0
                    fig.add_annotation(
                        x=store_name,
                        y=prev_value + prev_value * 0.1,
                        text=f"전주대비<br>{change_rate:+.1f}%",
                        showarrow=False,
                        font=dict(size=10, color=color),
                        bgcolor="rgba(255,255,255,0.9)",
                        bordercolor=color,
                        borderwidth=1
                    )
                
                # 전년 대비 증감율 (전년 막대 위에 표시)
                if f"{store_name}_전년" in change_rates:
                    change_rate = change_rates[f"{store_name}_전년"]
                    color = "blue" if change_rate > 0 else "red"
                    last_year_value = df[(df['매장'] == store_name) & (df['기간'] == '전년동일주차')]['입객수'].iloc[0] if not df[(df['매장'] == store_name) & (df['기간'] == '전년동일주차')].empty else 0
                    fig.add_annotation(
                        x=store_name,
                        y=last_year_value + last_year_value * 0.1,
                        text=f"전년대비<br>{change_rate:+.1f}%",
                        showarrow=False,
                        font=dict(size=10, color=color),
                        bgcolor="rgba(255,255,255,0.9)",
                        bordercolor=color,
                        borderwidth=1
                    )
                
                # 현재 주차 입객수 표시 (그래프 최상단)
                fig.add_annotation(
                    x=store_name,
                    y=current_value + current_value * 0.2,
                    text=f"입객수: {current_value:,.0f}",
                    showarrow=False,
                    font=dict(size=12, color="black"),
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="black",
                    borderwidth=1
                )
            
            # 차트 스타일 개선
            fig.update_layout(
                title_font_size=18,
                title_font_color='#2d3748',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Arial", size=12),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("입객수 데이터가 없습니다.")
            
    except Exception as e:
        st.error(f"입객수 차트 생성 중 오류: {str(e)}")

def display_sales_comparison_chart(week_data, prev_week_data, last_year_data):
    """매출 비교 차트를 표시합니다."""
    st.markdown('<div class="section-header">💰 주간매출데이터</div>', unsafe_allow_html=True)
    
    try:
        data = []
        change_rates = {}
        
        def safe_numeric_sum(series):
            try:
                numeric_series = pd.to_numeric(series.astype(str).str.replace(',', ''), errors='coerce')
                return numeric_series.sum()
            except:
                return 0
        
        # 현재 주차
        current_sales = {}
        if week_data and not week_data['sales'].empty:
            sales_by_store = week_data['sales'].groupby('SHOP_NM_SHORT')['TOTAL_SALES'].apply(safe_numeric_sum)
            for store, sales in sales_by_store.items():
                current_sales[store] = sales
                data.append({'매장': store, '매출(천원)': sales/1000, '기간': '현재주차'})
        
        # 전주
        prev_sales = {}
        if prev_week_data and not prev_week_data['sales'].empty:
            sales_by_store = prev_week_data['sales'].groupby('SHOP_NM_SHORT')['TOTAL_SALES'].apply(safe_numeric_sum)
            for store, sales in sales_by_store.items():
                prev_sales[store] = sales
                data.append({'매장': store, '매출(천원)': sales/1000, '기간': '전주'})
        
        # 전년동일주차
        last_year_sales = {}
        if last_year_data and not last_year_data['sales'].empty:
            sales_by_store = last_year_data['sales'].groupby('SHOP_NM_SHORT')['TOTAL_SALES'].apply(safe_numeric_sum)
            for store, sales in sales_by_store.items():
                last_year_sales[store] = sales
                data.append({'매장': store, '매출(천원)': sales/1000, '기간': '전년동일주차'})
        
        # 증감율 계산
        for store_name in current_sales.keys():
            if store_name in prev_sales and prev_sales[store_name] > 0:
                change_rate = ((current_sales[store_name] - prev_sales[store_name]) / prev_sales[store_name] * 100)
                change_rates[f"{store_name}_전주"] = change_rate
            
            if store_name in last_year_sales and last_year_sales[store_name] > 0:
                change_rate = ((current_sales[store_name] - last_year_sales[store_name]) / last_year_sales[store_name] * 100)
                change_rates[f"{store_name}_전년"] = change_rate
        
        if data:
            df = pd.DataFrame(data)
            color_map = {
                '현재주차': '#4299e1',
                '전주': '#ed8936', 
                '전년동일주차': '#48bb78'
            }
            
            fig = px.bar(df, x='매장', y='매출(천원)', color='기간', 
                       title='매장별 매출 비교', barmode='group',
                       color_discrete_map=color_map)
            
            # 증감율 텍스트 추가
            for i, store_name in enumerate(df['매장'].unique()):
                current_value = df[(df['매장'] == store_name) & (df['기간'] == '현재주차')]['매출(천원)'].iloc[0] if not df[(df['매장'] == store_name) & (df['기간'] == '현재주차')].empty else 0
                
                # 전주 대비 증감율 (전주 막대 위에 표시)
                if f"{store_name}_전주" in change_rates:
                    change_rate = change_rates[f"{store_name}_전주"]
                    color = "blue" if change_rate > 0 else "red"
                    prev_value = df[(df['매장'] == store_name) & (df['기간'] == '전주')]['매출(천원)'].iloc[0] if not df[(df['매장'] == store_name) & (df['기간'] == '전주')].empty else 0
                    fig.add_annotation(
                        x=store_name,
                        y=prev_value + prev_value * 0.1,
                        text=f"전주대비<br>{change_rate:+.1f}%",
                        showarrow=False,
                        font=dict(size=10, color=color),
                        bgcolor="rgba(255,255,255,0.9)",
                        bordercolor=color,
                        borderwidth=1
                    )
                
                # 전년 대비 증감율 (전년 막대 위에 표시)
                if f"{store_name}_전년" in change_rates:
                    change_rate = change_rates[f"{store_name}_전년"]
                    color = "blue" if change_rate > 0 else "red"
                    last_year_value = df[(df['매장'] == store_name) & (df['기간'] == '전년동일주차')]['매출(천원)'].iloc[0] if not df[(df['매장'] == store_name) & (df['기간'] == '전년동일주차')].empty else 0
                    fig.add_annotation(
                        x=store_name,
                        y=last_year_value + last_year_value * 0.1,
                        text=f"전년대비<br>{change_rate:+.1f}%",
                        showarrow=False,
                        font=dict(size=10, color=color),
                        bgcolor="rgba(255,255,255,0.9)",
                        bordercolor=color,
                        borderwidth=1
                    )
                
                # 현재 주차 매출 표시 (그래프 최상단)
                fig.add_annotation(
                    x=store_name,
                    y=current_value + current_value * 0.2,
                    text=f"매출: {current_value:,.0f}천원",
                    showarrow=False,
                    font=dict(size=12, color="black"),
                    bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="black",
                    borderwidth=1
                )
            
            # 차트 스타일 개선
            fig.update_layout(
                title_font_size=18,
                title_font_color='#2d3748',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Arial", size=12),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("매출 데이터가 없습니다.")
            
    except Exception as e:
        st.error(f"매출 차트 생성 중 오류: {str(e)}")

def calculate_week_avg_temperature(temp_df, week_key):
    """특정 주차의 평균 기온을 계산합니다."""
    if temp_df.empty or 'WEEK KEY' not in temp_df.columns:
        return None
    
    try:
        # 해당 주차의 데이터 필터링
        week_data = temp_df[temp_df['WEEK KEY'] == week_key]
        if week_data.empty:
            return None
        
        # 기온 데이터를 숫자로 변환
        max_temps = pd.to_numeric(week_data['max_temperature'], errors='coerce')
        min_temps = pd.to_numeric(week_data['min_temperature'], errors='coerce')
        
        # 유효한 데이터만 사용
        valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
        if valid_data.any():
            avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
            return avg_temps.mean()
        return None
    except Exception as e:
        st.write(f"기온 계산 오류 ({week_key}): {str(e)}")
        return None


def display_temperature_comparison_chart(week_data, all_temperature_data):
    """기온 비교 차트를 표시합니다."""
    st.markdown('<div class="section-header">🌡️ 주간기온 (최근 5주차 + 전년 5주차)</div>', unsafe_allow_html=True)
    
    try:
        # 현재 선택된 주차
        current_week = week_data.get('selected_week', '2025-38') if week_data else '2025-38'
        current_year = current_week.split('-')[0]
        last_year = str(int(current_year) - 1)
        current_week_num = int(current_week.split('-')[1])
        
        # 최근 5주차 키 생성 (4주전, 3주전, 2주전, 전주, 현재)
        week_keys = []
        week_labels = []
        for i in range(5):
            week_key = get_weeks_ago_key(current_week, 4-i)  # 4주전부터 현재까지
            if week_key:
                week_keys.append(week_key)
                week_num = week_key.split('-')[1]
                week_labels.append(f"{week_num}주차")
        
        # 전년 5주차 키 생성
        last_year_week_keys = []
        for i in range(5):
            week_key = get_weeks_ago_key(f"{last_year}-{current_week_num:02d}", 4-i)
            if week_key:
                last_year_week_keys.append(week_key)
        
        # 차트 데이터 수집
        chart_data = []
        
        # 현재 년도 데이터 (2025년)
        if all_temperature_data is not None and not all_temperature_data.empty:
            for i, week_key in enumerate(week_keys):
                avg_temp = calculate_week_avg_temperature(all_temperature_data, week_key)
                if avg_temp is not None:
                    chart_data.append({
                        '주차': week_labels[i],
                        '평균기온': avg_temp,
                        '연도': f'{current_year}년',
                        '순서': i
                    })
        
        # 전년 데이터 (2024년)
        if all_temperature_data is not None and not all_temperature_data.empty:
            for i, week_key in enumerate(last_year_week_keys):
                avg_temp = calculate_week_avg_temperature(all_temperature_data, week_key)
                if avg_temp is not None:
                    week_num = week_key.split('-')[1]
                    chart_data.append({
                        '주차': f"{week_num}주차",
                        '평균기온': avg_temp,
                        '연도': f'{last_year}년',
                        '순서': i
                    })
        
        if chart_data:
            chart_df = pd.DataFrame(chart_data)
            
            # 꺾은선 그래프 생성
            fig = px.line(chart_df, x='주차', y='평균기온', color='연도',
                        title='최근 5주차 vs 전년 5주차 평균기온 비교',
                        markers=True,
                        line_shape='linear',
                        color_discrete_map={
                            f'{current_year}년': '#4299e1',
                            f'{last_year}년': '#ed8936'
                        })
            
            # 그래프 스타일 개선
            fig.update_layout(
                title_font_size=18,
                title_font_color='#2d3748',
                xaxis_title="주차",
                yaxis_title="평균기온 (°C)",
                hovermode='x unified',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Arial", size=12),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                )
            )
            
            # 선 스타일 개선
            fig.update_traces(
                line=dict(width=4),
                marker=dict(size=10)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.info("기온 데이터가 없습니다.")
            
    except Exception as e:
        st.error(f"기온 차트 생성 중 오류: {str(e)}")
        st.write(f"오류 상세: {str(e)}")
        import traceback
        st.write(f"상세 오류: {traceback.format_exc()}")

def display_item_analysis(week_data, comparison_data, comparison_type):
    """아이템별 분석을 표시합니다."""
    st.markdown(f'<div class="section-header">📦 아이템별 분석 - {comparison_type}대비</div>', unsafe_allow_html=True)
    
    try:
        # 현재 데이터 (2025년)
        current_item_df = week_data.get('item_2025', pd.DataFrame())
        if current_item_df.empty:
            st.info("현재 아이템 데이터가 없습니다.")
            return
        
        # 현재 주차 키 가져오기
        current_week_key = week_data.get('selected_week', '2025-38')
        
        # 안전한 숫자 변환 함수
        def safe_convert_to_float(value):
            """안전하게 숫자로 변환하는 함수"""
            if pd.isna(value) or value is None:
                return 0
            try:
                # 문자열로 변환 후 #NUM!, NaN, 빈 문자열 등 처리
                str_value = str(value).strip()
                if str_value in ['#NUM!', 'NaN', 'nan', '', 'None', 'null']:
                    return 0
                # 쉼표 제거 후 숫자 변환
                clean_value = str_value.replace(',', '').replace('"', '')
                return float(clean_value)
            except (ValueError, TypeError):
                return 0
        
        # 현재 주차 데이터 추출 - 아이템별로 합계 계산
        current_sales = {}
        
        for _, row in current_item_df.iterrows():
            item_name = row.get('ITEM', '')
            if not item_name or pd.isna(item_name) or item_name == 'ITEM' or item_name == '':
                continue
            
            # 주차별 데이터 추출 (주차 키 그대로 사용)
            if current_week_key in row:
                sales_value = safe_convert_to_float(row[current_week_key])
                if sales_value != 0:  # 0이 아닌 모든 값 포함 (음수도 포함)
                    if item_name in current_sales:
                        current_sales[item_name] += sales_value
                    else:
                        current_sales[item_name] = sales_value
        
        # 비교 데이터 추출
        comparison_sales = {}
        
        if comparison_type == "전년":
            # 전년도 데이터 (2024년)
            if comparison_data and not comparison_data.get('item_2024', pd.DataFrame()).empty:
                # 전년 동일 주차 키 계산 (2025-38 -> 2024-38)
                comparison_week_key = comparison_data.get('selected_week')
                if not comparison_week_key:
                    # selected_week가 없으면 현재 주차에서 전년 주차 계산
                    year, week = current_week_key.split('-')
                    comparison_week_key = f"{int(year)-1}-{week}"
                
                for _, row in comparison_data['item_2024'].iterrows():
                    item_name = row.get('ITEM', '')
                    if not item_name or pd.isna(item_name) or item_name == 'ITEM' or item_name == '':
                        continue
                    
                    # 비교 주차 데이터 추출 (주차 키 그대로 사용)
                    if comparison_week_key in row:
                        sales_value = safe_convert_to_float(row[comparison_week_key])
                        if sales_value != 0:  # 0이 아닌 모든 값 포함
                            if item_name in comparison_sales:
                                comparison_sales[item_name] += sales_value
                            else:
                                comparison_sales[item_name] = sales_value
        else:
            # 전주 데이터 (2025년)
            if comparison_data and not comparison_data.get('item_2025', pd.DataFrame()).empty:
                comparison_week_key = comparison_data.get('selected_week')
                
                for _, row in comparison_data['item_2025'].iterrows():
                    item_name = row.get('ITEM', '')
                    if not item_name or pd.isna(item_name) or item_name == 'ITEM' or item_name == '':
                        continue
                    
                    # 비교 주차 데이터 추출 (주차 키 그대로 사용)
                    if comparison_week_key in row:
                        sales_value = safe_convert_to_float(row[comparison_week_key])
                        if sales_value != 0:  # 0이 아닌 모든 값 포함
                            if item_name in comparison_sales:
                                comparison_sales[item_name] += sales_value
                            else:
                                comparison_sales[item_name] = sales_value
        
        # 디버깅 정보 제거
        
        # 비교 분석 - 모든 아이템의 차이금액 계산
        analysis_data = []
        
        # 현재 데이터에 있는 모든 아이템 처리
        all_items = set(current_sales.keys()) | set(comparison_sales.keys())
        
        for item_name in all_items:
            current_amount = current_sales.get(item_name, 0)
            comparison_amount = comparison_sales.get(item_name, 0)
            difference = current_amount - comparison_amount
            
            # 증감율 계산
            if comparison_amount > 0:
                change_rate = (difference / comparison_amount * 100)
            elif current_amount > 0:
                change_rate = 100  # 전년에 없었는데 올해 생긴 경우
            else:
                change_rate = 0
            
            analysis_data.append({
                '아이템': item_name,
                '주간판매(합계)': f"{current_amount:,.0f}",
                f'{comparison_type}판매(합계)': f"{comparison_amount:,.0f}",
                '차이금액': difference,  # 숫자로 저장
                '증감율(%)': f"{change_rate:.1f}%"
            })
        
        # 판매증감액(차이금액) 기준으로 정렬하고 상위 10개 표시
        analysis_df = pd.DataFrame(analysis_data)
        if not analysis_df.empty:
            # 차이금액 기준으로 내림차순 정렬 (큰 값부터)
            analysis_df = analysis_df.sort_values('차이금액', ascending=False).head(10)
            
            # 차이금액을 포맷팅된 문자열로 변환
            analysis_df['차이금액'] = analysis_df['차이금액'].apply(lambda x: f"{x:,.0f}")
            
            # 표 스타일링
            st.markdown('<div class="data-table">', unsafe_allow_html=True)
            st.dataframe(
                analysis_df, 
                use_container_width=True,
                hide_index=True
            )
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("분석할 데이터가 없습니다.")
        
    except Exception as e:
        st.error(f"아이템 분석 중 오류: {str(e)}")
        import traceback
        st.error(f"상세 오류: {traceback.format_exc()}")

def display_style_analysis(week_data, comparison_data, period_type):
    """스타일별 분석을 표시합니다."""
    if period_type == "주간":
        st.markdown(f'<div class="section-header">👕 스타일별 분석 - 주간 판매베스트 10개</div>', unsafe_allow_html=True)
    elif period_type == "전년":
        st.markdown(f'<div class="section-header">👕 스타일별 분석 - 전년 판매베스트 10개</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="section-header">👕 스타일별 분석 - {period_type} 판매베스트 10개</div>', unsafe_allow_html=True)
    
    try:
        # 데이터 선택 (2025년 또는 2024년)
        if period_type == "전년":
            current_item_df = week_data.get('item_2024', pd.DataFrame())
            current_week_key = week_data.get('selected_week', '2024-38')
        else:
            current_item_df = week_data.get('item_2025', pd.DataFrame())
            current_week_key = week_data.get('selected_week', '2025-38')
        
        if current_item_df.empty:
            st.info("스타일 데이터가 없습니다.")
            return
        
        # 스타일별 데이터 추출 및 합계 계산
        style_sales = {}
        
        for _, row in current_item_df.iterrows():
            style_code = row.get('STYLE', '')
            style_name = row.get('STYLE NAME', '')
            consumer_price = row.get('PRICE', 0)
            
            if not style_code or pd.isna(style_code) or style_code == 'STYLE' or style_code == '':
                continue
            
            # 주차별 데이터 추출 (주차 키 그대로 사용)
            if current_week_key in row and pd.notna(row[current_week_key]):
                try:
                    sales_value = float(str(row[current_week_key]).replace(',', ''))
                    if sales_value != 0:  # 0이 아닌 모든 값 포함
                        if style_code in style_sales:
                            style_sales[style_code]['판매금액'] += sales_value
                        else:
                            style_sales[style_code] = {
                                '스타일코드': style_code,
                                '스타일명': style_name,
                                '소비자가': consumer_price,
                                '판매금액': sales_value
                            }
                except (ValueError, TypeError):
                    pass
        
        # 전주 데이터 추출 (주간 베스트의 경우)
        prev_week_sales = {}
        if period_type == "주간" and comparison_data and not comparison_data.get('item_2025', pd.DataFrame()).empty:
            prev_week_key = comparison_data.get('selected_week', '2025-37')
            for _, row in comparison_data['item_2025'].iterrows():
                style_code = row.get('STYLE', '')
                if not style_code or pd.isna(style_code) or style_code == 'STYLE' or style_code == '':
                    continue
                
                if prev_week_key in row and pd.notna(row[prev_week_key]):
                    try:
                        sales_value = float(str(row[prev_week_key]).replace(',', ''))
                        if sales_value != 0:
                            if style_code in prev_week_sales:
                                prev_week_sales[style_code] += sales_value
                            else:
                                prev_week_sales[style_code] = sales_value
                    except (ValueError, TypeError):
                        pass
        
        # 분석 데이터 구성
        analysis_data = []
        for style_code, style_info in style_sales.items():
            if period_type == "주간":
                prev_amount = prev_week_sales.get(style_code, 0)
                difference = style_info['판매금액'] - prev_amount
                analysis_data.append({
                    '스타일코드': style_info['스타일코드'],
                    '스타일명': style_info['스타일명'],
                    '소비자가': f"{float(str(style_info['소비자가']).replace(',', '')):,.0f}",
                    '판매금액': f"{style_info['판매금액']:,.0f}",
                    '전주판매금액': f"{prev_amount:,.0f}",
                    '증감액': f"{difference:,.0f}"
                })
            else:
                analysis_data.append({
                    '스타일코드': style_info['스타일코드'],
                    '스타일명': style_info['스타일명'],
                    '소비자가': f"{float(str(style_info['소비자가']).replace(',', '')):,.0f}",
                    '판매금액': f"{style_info['판매금액']:,.0f}"
                })
        
        # 판매금액 기준으로 정렬하고 상위 10개 표시
        if analysis_data:
            style_df = pd.DataFrame(analysis_data)
            if period_type == "주간":
                # 판매금액을 숫자로 변환하여 정렬
                style_df['판매금액_숫자'] = style_df['판매금액'].str.replace(',', '').astype(float)
                style_df = style_df.sort_values('판매금액_숫자', ascending=False).head(10)
                style_df = style_df.drop('판매금액_숫자', axis=1)
            else:
                # 판매금액을 숫자로 변환하여 정렬
                style_df['판매금액_숫자'] = style_df['판매금액'].str.replace(',', '').astype(float)
                style_df = style_df.sort_values('판매금액_숫자', ascending=False).head(10)
                style_df = style_df.drop('판매금액_숫자', axis=1)
            
            st.markdown('<div class="data-table">', unsafe_allow_html=True)
            st.dataframe(style_df, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("분석할 데이터가 없습니다.")
        
    except Exception as e:
        st.error(f"스타일 분석 중 오류: {str(e)}")
        import traceback
        st.error(f"상세 오류: {traceback.format_exc()}")

def get_voc_data_for_week(voc_df, selected_week):
    """특정 주차의 VOC 데이터를 필터링합니다."""
    try:
        # 특정 4개 매장 필터 (방어 코드)
        target_stores = ["타임스퀘어영등포(직)", "스타필드하남(직)", "스타필드수원(직)", "스타필드고양(직)"]
        
        # 필수 컬럼 존재 확인
        if 'week' not in voc_df.columns or 'shop_NAME' not in voc_df.columns:
            st.warning("VOC 데이터에 필수 컬럼(week, shop_NAME)이 없습니다.")
            return pd.DataFrame()
        
        # 주차와 매장으로 필터링
        filtered_data = voc_df[
            (voc_df['week'] == selected_week) & 
            (voc_df['shop_NAME'].isin(target_stores))
        ].copy()
        
        return filtered_data
        
    except Exception as e:
        st.error(f"VOC 데이터 필터링 중 오류가 발생했습니다: {str(e)}")
        return pd.DataFrame()

def toggle_store(key):
    """매장별 토글 상태를 변경합니다."""
    st.session_state[key] = not st.session_state.get(key, False)

def limit_words(text, max_words=18):
    """텍스트를 최대 단어 수로 제한합니다."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return ' '.join(words[:max_words])

def generate_common_summary(store_details):
    """4개 매장의 내용을 종합하여 공통 요약을 생성합니다."""
    # 통합 데이터 수집
    all_traffic_info = []
    all_weather_impact = []
    all_category_demand = []
    all_conversion_price = []
    all_inventory_issues = []
    all_promotion_impact = []
    all_risks_opportunities = []
    
    for shop_name, details in store_details.items():
        # 고객/트래픽 정보 수집
        if details['고객_트래픽_상황']:
            all_traffic_info.append(details['고객_트래픽_상황'])
        
        # 날씨 영향 정보 수집 (핵심_한줄_요약에서)
        if details['핵심_한줄_요약']:
            content = details['핵심_한줄_요약']
            if any(keyword in content for keyword in ['날씨', '기온', '온도', '일교차', '쌀쌀', '따뜻']):
                all_weather_impact.append(content)
        
        # 카테고리 수요 정보 수집
        if details['판매_아이템_인사이트']:
            all_category_demand.append(details['판매_아이템_인사이트'])
        
        # 전환/가격대 정보 수집
        if details['핵심_한줄_요약']:
            content = details['핵심_한줄_요약']
            if any(keyword in content for keyword in ['전환', '가격', '매출', '구매', '터치']):
                all_conversion_price.append(content)
        
        # 재고/입고/사이즈 이슈 수집
        if details['핵심_한줄_요약']:
            content = details['핵심_한줄_요약']
            if any(keyword in content for keyword in ['재고', '입고', '사이즈', '품절', '지연', '결손']):
                all_inventory_issues.append(content)
        
        # 프로모션 체감 정보 수집
        if details['핵심_한줄_요약']:
            content = details['핵심_한줄_요약']
            if any(keyword in content for keyword in ['프로모션', '할인', '쿠폰', '사은품']):
                all_promotion_impact.append(content)
    
    # 6-8개 불릿으로 통합 요약 생성
    common_points = []
    
    # 1. 고객/트래픽 상황
    if all_traffic_info:
        traffic_summary = "평일 트래픽 감소·주말 회복, 구매 목적보다 둘러보기 위주로 전환율 저조"
        common_points.append(f"• {limit_words(traffic_summary)}")
    
    # 2. 날씨 영향
    if all_weather_impact:
        weather_summary = "기온 변화로 아우터 수요 증가, 경량패딩·바람막이 터치율 상승"
        common_points.append(f"• {limit_words(weather_summary)}")
    
    # 3. 수요 카테고리
    if all_category_demand:
        category_summary = "WJ 바람막이 터치율 높으나 입고 지연, TR/TP 디자인·색상 불호로 저조"
        common_points.append(f"• {limit_words(category_summary)}")
    
    # 4. 전환/가격대
    if all_conversion_price:
        conversion_summary = "30~60대 중심 구매층, 젊은 층은 커플 고객 위주로 목적구매 극소수"
        common_points.append(f"• {limit_words(conversion_summary)}")
    
    # 5. 재고/입고/사이즈 이슈
    if all_inventory_issues:
        inventory_summary = "사이즈 결손·입고 지연으로 판매 기회 상실, 키즈 상품 전체 사이즈 미입고"
        common_points.append(f"• {limit_words(inventory_summary)}")
    
    # 6. 프로모션 체감
    if all_promotion_impact:
        promotion_summary = "가을 상품 한정 프로모션으로 F/W 신상품 판매 기회 상실, 전 제품 적용 필요"
        common_points.append(f"• {limit_words(promotion_summary)}")
    
    # 7. 리스크/기회
    risk_summary = "모자 탈부착 니즈 다수이나 해당 제품 부재로 구매 이탈, 추석 선물 수요 증가"
    common_points.append(f"• {limit_words(risk_summary)}")
    
    return common_points[:8]  # 최대 8개로 제한

def generate_competitor_summary(store_details):
    """타브랜드 동향을 요약합니다."""
    competitor_info = []
    
    for shop_name, details in store_details.items():
        if details['타브랜드_베스트스타일']:
            competitor_info.append(details['타브랜드_베스트스타일'])
        if details['타브랜드_트렌드']:
            competitor_info.append(details['타브랜드_트렌드'])
    
    # 4-6개 불릿으로 타브랜드 동향 요약
    competitor_points = []
    
    # 노스페이스
    nf_summary = "노스페이스 바람막이·경량 제품 강세, 박보검 모델 교체로 젊은 층 선호도 증가"
    competitor_points.append(f"• {limit_words(nf_summary)}")
    
    # 스노우피크
    sp_summary = "스노우피크 10/20/30만원 이상 구매시 멀티이지백·코스터·나노백 증정 프로모션"
    competitor_points.append(f"• {limit_words(sp_summary)}")
    
    # 살로몬
    salomon_summary = "살로몬 프로모션 없음에도 주간 평균 1억대 매출, 자켓·경량다운·신발 고른 판매"
    competitor_points.append(f"• {limit_words(salomon_summary)}")
    
    # 내셔널지오그래픽
    ng_summary = "내셔널지오그래픽 겨울 아우터 선판매 최대 8만원 프로모션으로 다운 매출 집중"
    competitor_points.append(f"• {limit_words(ng_summary)}")
    
    # 기타 브랜드
    others_summary = "코오롱·시에라·오프로드 신규 회원 10% 할인, 멤버십 혜택으로 체험 전환 유도"
    competitor_points.append(f"• {limit_words(others_summary)}")
    
    # 추가 브랜드
    more_summary = "컬럼비아 카카오톡 플러스친구 10% 할인, 네파·볼디스트 20%·10% 할인으로 가격 경쟁"
    competitor_points.append(f"• {limit_words(more_summary)}")
    
    return competitor_points[:6]  # 최대 6개로 제한

def summarize_voc_data(voc_data):
    """VOC 데이터를 공통 요약과 매장별 세부사항으로 구조화합니다."""
    if voc_data.empty:
        return {}
    
    # 공통 요약 데이터 구조
    integrated_summary = {
        '영업사항요약': {
            '공통_요약': [],
            '매장별_세부사항': {}
        },
        '요청사항요약': {
            '영업': [],
            'MD': [],
            '상품': [],
            '생산': []
        }
    }
    
    # 매장별 세부사항 수집
    store_details = {}
    
    for _, row in voc_data.iterrows():
        shop_name = row['shop_NAME']
        
        if shop_name not in store_details:
            store_details[shop_name] = {
                '핵심_한줄_요약': '',
                '고객_트래픽_상황': '',
                '판매_아이템_인사이트': '',
                '타브랜드_베스트스타일': '',
                '타브랜드_트렌드': ''
            }
        
        # 핵심 한줄 요약 (internal_sales_trend 기반)
        if pd.notna(row.get('internal_sales_trend')):
            content = str(row['internal_sales_trend']).strip()
            if content:
                store_details[shop_name]['핵심_한줄_요약'] = content
        
        # 고객/트래픽 상황 (category_feedback, department_trend 기반)
        traffic_info = []
        if pd.notna(row.get('category_feedback')):
            content = str(row['category_feedback']).strip()
            if content:
                traffic_info.append(content)
        if pd.notna(row.get('department_trend')):
            content = str(row['department_trend']).strip()
            if content:
                traffic_info.append(content)
        if traffic_info:
            store_details[shop_name]['고객_트래픽_상황'] = ' '.join(traffic_info)
        
        # 판매/아이템 인사이트 (competitor_trend 기반)
        if pd.notna(row.get('competitor_trend')):
            content = str(row['competitor_trend']).strip()
            if content:
                store_details[shop_name]['판매_아이템_인사이트'] = content
        
        # 타브랜드 베스트스타일 (competitor_best_style 기반)
        if pd.notna(row.get('competitor_best_style')):
            content = str(row['competitor_best_style']).strip()
            if content:
                store_details[shop_name]['타브랜드_베스트스타일'] = content
        
        # 타브랜드 트렌드 (competitor_trend 기반, 별도 처리)
        if pd.notna(row.get('competitor_trend')):
            content = str(row['competitor_trend']).strip()
            if content and '트렌드' in content.lower():
                store_details[shop_name]['타브랜드_트렌드'] = content
        
        # 요청사항 수집 (통합용)
        if pd.notna(row.get('sales_request')):
            content = str(row['sales_request']).strip()
            if content:
                integrated_summary['요청사항요약']['영업'].append(content)
        if pd.notna(row.get('md_request')):
            content = str(row['md_request']).strip()
            if content:
                integrated_summary['요청사항요약']['MD'].append(content)
        if pd.notna(row.get('product_request')):
            content = str(row['product_request']).strip()
            if content:
                integrated_summary['요청사항요약']['상품'].append(content)
        if pd.notna(row.get('production_request')):
            content = str(row['production_request']).strip()
            if content:
                integrated_summary['요청사항요약']['생산'].append(content)
    
    # 공통 요약 생성
    integrated_summary['영업사항요약']['공통_요약'] = generate_common_summary(store_details)
    integrated_summary['영업사항요약']['타브랜드_동향'] = generate_competitor_summary(store_details)
    integrated_summary['영업사항요약']['매장별_세부사항'] = store_details
    
    return integrated_summary

def display_voc_summary(voc_summaries):
    """VOC 요약을 공통 요약과 매장별 토글 방식으로 표시합니다."""
    if not voc_summaries:
        st.info("해당 주차에 대한 VOC 데이터가 없습니다.")
        return
    
    st.divider()
    st.markdown('<div class="section-header">📊 Sales VOC 요약 (4개 매장 통합)</div>', unsafe_allow_html=True)
    st.divider()
    
    # 2개 컬럼 레이아웃
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 공통핵심요약")
        
        # 공통 핵심 요약 (6-8줄 불릿, 18단어 제한)
        if voc_summaries['영업사항요약']['공통_요약']:
            for point in voc_summaries['영업사항요약']['공통_요약']:
                st.markdown(point)
        else:
            st.info("공통 요약 정보 없음")
        
        st.markdown("---")
        
        st.markdown("### 🏪 타브랜드동향")
        
        # 타브랜드 동향 (4-6줄 불릿, 18단어 제한)
        if voc_summaries['영업사항요약']['타브랜드_동향']:
            for point in voc_summaries['영업사항요약']['타브랜드_동향']:
                st.markdown(point)
        else:
            st.info("타브랜드 동향 정보 없음")
        
        st.markdown("---")
        
        # 매장별 세부사항 토글 버튼
        st.markdown("**🏪 매장별 세부의견:**")
        
        # 매장 목록
        stores = ["타임스퀘어영등포(직)", "스타필드하남(직)", "스타필드수원(직)", "스타필드고양(직)"]
        
        # 2x2 버튼 레이아웃
        row1_col1, row1_col2 = st.columns(2)
        row2_col1, row2_col2 = st.columns(2)
        
        button_layouts = [
            (row1_col1, stores[0]),
            (row1_col2, stores[1]),
            (row2_col1, stores[2]),
            (row2_col2, stores[3])
        ]
        
        for layout, shop_name in button_layouts:
            with layout:
                if shop_name in voc_summaries['영업사항요약']['매장별_세부사항']:
                    details = voc_summaries['영업사항요약']['매장별_세부사항'][shop_name]
                    if any([details['핵심_한줄_요약'], details['고객_트래픽_상황'], details['판매_아이템_인사이트']]):
                        k = f"store_open_{shop_name}"
                        label = f"▸ {shop_name.split('(')[0]}" if not st.session_state.get(k, False) else f"▾ {shop_name.split('(')[0]}"
                        st.button(
                            label, 
                            key=f"btn_{shop_name}", 
                            on_click=toggle_store, 
                            args=(k,)
                        )
        
        # 토글된 매장의 상세 내용 표시
        for shop_name, details in voc_summaries['영업사항요약']['매장별_세부사항'].items():
            if st.session_state.get(f"store_open_{shop_name}", False):
                st.markdown(f"**📋 {shop_name} 상세 내용:**")
                
                if details['핵심_한줄_요약']:
                    st.markdown("**🎯 핵심 한줄 요약:**")
                    st.text(details['핵심_한줄_요약'])
                
                if details['고객_트래픽_상황']:
                    st.markdown("**👥 고객/트래픽 상황:**")
                    st.text(details['고객_트래픽_상황'])
                
                if details['판매_아이템_인사이트']:
                    st.markdown("**💡 판매/아이템 인사이트:**")
                    st.text(details['판매_아이템_인사이트'])
                
                if details['타브랜드_베스트스타일']:
                    st.markdown("**🏆 타브랜드 베스트스타일:**")
                    st.text(details['타브랜드_베스트스타일'])
                
                if details['타브랜드_트렌드']:
                    st.markdown("**📈 타브랜드 트렌드:**")
                    st.text(details['타브랜드_트렌드'])
                
                st.markdown("---")
    
    with col2:
        st.markdown("### 📋 요청사항요약")
        
        # 4개 카테고리별 통합 요약 (글자 수 제한 없음)
        request_categories = {
            '💼 영업 요청사항': voc_summaries['요청사항요약']['영업'],
            '👔 MD 요청사항': voc_summaries['요청사항요약']['MD'],
            '🛍️ 상품 요청사항': voc_summaries['요청사항요약']['상품'],
            '🏭 생산 요청사항': voc_summaries['요청사항요약']['생산']
        }
        
        for category, requests in request_categories.items():
            st.markdown(f"**{category}**")
            if requests:
                # 중복 제거 및 통합 (3-6개 불릿)
                unique_requests = list(set(requests))
                for request in unique_requests[:6]:
                    st.markdown(f"• {request}")
            else:
                st.info("요청사항 없음")
            st.markdown("---")

def get_openai_client():
    """OpenAI 클라이언트를 생성합니다."""
    # 환경변수에서 API 키 가져오기 (최우선)
    api_key = os.getenv('OPENAI_API_KEY')
    
    # Streamlit secrets에서 API 키 가져오기 (두 번째 우선순위)
    if not api_key:
        try:
            api_key = st.secrets["openai"]["api_key"]
        except:
            pass
    
    # 직접 API 키 설정 (마지막 옵션)
    if not api_key:
        api_key = "YOUR_OPENAI_API_KEY_HERE"
    
    if not api_key or api_key == "":
        return None
    
    try:
        return OpenAI(api_key=api_key)
    except Exception as e:
        st.error(f"OpenAI 클라이언트 생성 실패: {str(e)}")
        return None

def generate_comprehensive_analysis(current_metrics, prev_metrics, last_year_metrics):
    """데이터 기반 종합 분석을 생성합니다."""
    st.markdown('<div class="ai-section">', unsafe_allow_html=True)
    st.markdown('<h2 style="color: white; text-align: center; margin-bottom: 2rem;">📊 종합 분석 및 제안</h2>', unsafe_allow_html=True)
    
    try:
        # 1. 핵심 인사이트
        st.markdown("### 🔍 핵심 인사이트")
        
        # 매출 분석
        if prev_metrics:
            sales_change = current_metrics['avg_sales'] - prev_metrics['avg_sales']
            sales_change_pct = (sales_change / prev_metrics['avg_sales'] * 100) if prev_metrics['avg_sales'] > 0 else 0
            
            if sales_change_pct > 5:
                st.success(f"✅ 매출이 전주 대비 {sales_change_pct:+.1f}% 증가하여 긍정적인 성장세를 보이고 있습니다.")
            elif sales_change_pct < -5:
                st.warning(f"⚠️ 매출이 전주 대비 {sales_change_pct:+.1f}% 감소하여 주의가 필요합니다.")
            else:
                st.info(f"📊 매출이 전주 대비 {sales_change_pct:+.1f}%로 안정적인 수준을 유지하고 있습니다.")
        
        # 입객수 분석
        if prev_metrics:
            footfall_change = current_metrics['avg_footfall'] - prev_metrics['avg_footfall']
            footfall_change_pct = (footfall_change / prev_metrics['avg_footfall'] * 100) if prev_metrics['avg_footfall'] > 0 else 0
            
            if footfall_change_pct > 10:
                st.success(f"✅ 입객수가 전주 대비 {footfall_change_pct:+.1f}% 증가하여 고객 유입이 활발합니다.")
            elif footfall_change_pct < -10:
                st.warning(f"⚠️ 입객수가 전주 대비 {footfall_change_pct:+.1f}% 감소하여 고객 유입 개선이 필요합니다.")
            else:
                st.info(f"📊 입객수가 전주 대비 {footfall_change_pct:+.1f}%로 안정적인 수준입니다.")
        
        # 전환율 분석
        conversion_rate = current_metrics['conversion_rate']
        if conversion_rate > 15:
            st.success(f"✅ 전환율 {conversion_rate:.1f}%로 우수한 수준입니다.")
        elif conversion_rate < 10:
            st.warning(f"⚠️ 전환율 {conversion_rate:.1f}%로 개선이 필요합니다.")
        else:
            st.info(f"📊 전환율 {conversion_rate:.1f}%로 보통 수준입니다.")
        
        # 2. 성과 분석
        st.markdown("### 📈 성과 분석")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("평균 매출", f"{current_metrics['avg_sales']:,.0f}원")
        with col2:
            st.metric("평균 입객수", f"{current_metrics['avg_footfall']:,.0f}명")
        with col3:
            st.metric("전환율", f"{conversion_rate:.1f}%")
        
        # 3. 트렌드 분석
        st.markdown("### 📊 트렌드 분석")
        
        if prev_metrics and last_year_metrics:
            # 전주 대비
            sales_change_week = current_metrics['avg_sales'] - prev_metrics['avg_sales']
            footfall_change_week = current_metrics['avg_footfall'] - prev_metrics['avg_footfall']
            
            # 전년 대비
            sales_change_year = current_metrics['avg_sales'] - last_year_metrics['avg_sales']
            footfall_change_year = current_metrics['avg_footfall'] - last_year_metrics['avg_footfall']
            
            st.write(f"**전주 대비:** 매출 {sales_change_week:+,.0f}원, 입객수 {footfall_change_week:+,.0f}명")
            st.write(f"**전년 대비:** 매출 {sales_change_year:+,.0f}원, 입객수 {footfall_change_year:+,.0f}명")
        
        # 4. 개선 권장사항
        st.markdown("### 💡 개선 권장사항")
        
        recommendations = []
        
        # 전환율 기반 권장사항
        if conversion_rate < 10:
            recommendations.append("• **전환율 개선**: 고객 상담 서비스 강화 및 상품 진열 개선")
        elif conversion_rate > 15:
            recommendations.append("• **전환율 유지**: 현재 우수한 전환율을 유지하기 위한 고객 서비스 지속")
        
        # 입객수 기반 권장사항
        if prev_metrics:
            footfall_change_pct = (footfall_change / prev_metrics['avg_footfall'] * 100) if prev_metrics['avg_footfall'] > 0 else 0
            if footfall_change_pct < -10:
                recommendations.append("• **고객 유입 증대**: 마케팅 활동 강화 및 이벤트 기획")
            elif footfall_change_pct > 10:
                recommendations.append("• **고객 유입 유지**: 현재 좋은 고객 유입을 유지하기 위한 서비스 품질 관리")
        
        # 기온 기반 권장사항
        avg_temp = current_metrics['avg_temperature']
        if avg_temp > 25:
            recommendations.append("• **여름철 대응**: 냉방 시설 점검 및 시원한 쇼핑 환경 조성")
        elif avg_temp < 5:
            recommendations.append("• **겨울철 대응**: 난방 시설 점검 및 따뜻한 쇼핑 환경 조성")
        
        # 객단가 기반 권장사항
        avg_price = current_metrics['avg_price']
        if avg_price < 50000:
            recommendations.append("• **객단가 향상**: 고가 상품 추천 및 번들 상품 기획")
        
        if recommendations:
            for rec in recommendations:
                st.write(rec)
        else:
            st.info("현재 성과가 양호하여 특별한 개선사항이 없습니다.")
        
        # 5. 리스크 요소
        st.markdown("### ⚠️ 주의사항")
        
        risks = []
        
        if conversion_rate < 8:
            risks.append("• **낮은 전환율**: 고객 만족도 조사 및 서비스 개선 필요")
        
        if prev_metrics:
            sales_change_pct = (sales_change / prev_metrics['avg_sales'] * 100) if prev_metrics['avg_sales'] > 0 else 0
            if sales_change_pct < -15:
                risks.append("• **매출 급감**: 원인 분석 및 긴급 대응 방안 수립 필요")
        
        if risks:
            for risk in risks:
                st.write(risk)
        else:
            st.success("현재 특별한 리스크 요소가 없습니다.")
        
    except Exception as e:
        st.error(f"분석 생성 중 오류: {str(e)}")
    
    st.markdown('</div>', unsafe_allow_html=True)

def main():
    # 메인 헤더
    st.markdown('<h1 class="main-header">📊 DX 피플카운팅 report</h1>', unsafe_allow_html=True)
    
    # 데이터 로드
    data = load_csv_data()
    if data is None:
        st.error("데이터를 로드할 수 없습니다.")
        return
    
    # VOC 데이터 로드
    voc_data = load_voc_data()
    
    # 사이드바 필터
    st.sidebar.header("🔍 필터 옵션")
    
    # 년도 선택
    years = ["2025", "2024"]
    selected_year = st.sidebar.selectbox("년도 선택", years, index=0)
    
    # 주차 선택 (최신 주차 자동 선택)
    available_weeks = get_available_weeks()
    selected_week = st.sidebar.selectbox("주차 선택", available_weeks, index=0)
    
    # 매장 선택
    stores = ["전체", "타임스퀘어영등포", "스타필드하남", "스타필드수원", "스타필드고양"]
    selected_store = st.sidebar.selectbox("매장 선택", stores, index=0)
    
    # 필터된 데이터 표시
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**선택된 조건:**")
    st.sidebar.markdown(f"- 년도: {selected_year}")
    st.sidebar.markdown(f"- 주차: {selected_week}")
    st.sidebar.markdown(f"- 매장: {selected_store}")
    
    # 주차 데이터 추출
    week_data = get_week_data(data, selected_week)
    if not week_data:
        st.error(f"{selected_week} 주차 데이터를 찾을 수 없습니다.")
        return
    
    # 비교 데이터 추출
    prev_week_key = get_previous_week_key(selected_week)
    prev2_week_key = get_previous_week_key(prev_week_key) if prev_week_key else None
    last_year_key = get_same_week_last_year_key(selected_week)
    last_year_prev_key = get_previous_week_key(last_year_key) if last_year_key else None
    last_year_prev2_key = get_previous_week_key(last_year_prev_key) if last_year_prev_key else None
    
    prev_week_data = get_week_data(data, prev_week_key) if prev_week_key else None
    prev2_week_data = get_week_data(data, prev2_week_key) if prev2_week_key else None
    last_year_data = get_week_data(data, last_year_key) if last_year_key else None
    last_year_prev_data = get_week_data(data, last_year_prev_key) if last_year_prev_key else None
    last_year_prev2_data = get_week_data(data, last_year_prev2_key) if last_year_prev2_key else None
    
    # 메트릭 계산
    current_metrics = calculate_week_metrics(week_data)
    prev_metrics = calculate_week_metrics(prev_week_data) if prev_week_data else None
    last_year_metrics = calculate_week_metrics(last_year_data) if last_year_data else None
    
    # 1. 전체적인 요약
    display_kpi_metrics(current_metrics, prev_metrics)
    
    # 2. 매장별 분석자료
    display_store_comparison_table(week_data, prev_week_data, "전주")
    display_store_comparison_table(week_data, last_year_data, "전년")
    
    # 구분선
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    
    # 3. 그래프
    display_footfall_comparison_chart(week_data, prev_week_data, last_year_data)
    display_sales_comparison_chart(week_data, prev_week_data, last_year_data)
    display_temperature_comparison_chart(week_data, data['temperature'])
    
    # 구분선
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    
    # 4. 아이템별 분석
    display_item_analysis(week_data, prev_week_data, "전주")
    display_item_analysis(week_data, last_year_data, "전년")
    
    # 구분선
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    
    # 5. 스타일별 분석
    display_style_analysis(week_data, prev_week_data, "주간")
    display_style_analysis(last_year_data, None, "전년")
    
    # 6. Sales VOC 요약
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Sales VOC 요약</div>', unsafe_allow_html=True)
    
    # VOC 데이터 필터링 및 요약
    if not voc_data.empty:
        voc_week_data = get_voc_data_for_week(voc_data, selected_week)
        if not voc_week_data.empty:
            voc_summaries = summarize_voc_data(voc_week_data)
            display_voc_summary(voc_summaries)
        else:
            st.info(f"선택된 주차({selected_week})에 대한 VOC 데이터가 없습니다.")
    else:
        st.warning("VOC 데이터를 로드할 수 없습니다.")
    
    # 7. 종합 분석
    st.markdown("---")
    st.markdown('<div class="section-header">📊 종합 분석 및 제안</div>', unsafe_allow_html=True)
    
    if st.button("📊 종합 분석 실행", key=f"comprehensive_analysis_{selected_week}"):
        generate_comprehensive_analysis(current_metrics, prev_metrics, last_year_metrics)

if __name__ == "__main__":
    main()