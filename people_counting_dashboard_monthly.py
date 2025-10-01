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
    page_title="People Counting Dashboard - Monthly Analysis",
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
            raise ValueError(f"파일 {file_path}의 인코딩을 감지할 수 없습니다.")
        
        # CSV 파일 로드
        sales_df = read_csv_with_encoding("discovery sales.csv")
        temp_df = read_csv_with_encoding("discovery temper.csv")
        footfall_df = read_csv_with_encoding("discovery counting.csv")
        item_2025_df = read_csv_with_encoding("discovery item2025.csv")
        item_2024_df = read_csv_with_encoding("discovery item2024.csv")
        
        # 데이터 정제
        for df in [item_2025_df, item_2024_df]:
            if not df.empty:
                df = df.replace('#NUM!', 0)
                df = df.replace('', 0)
                for col in df.columns:
                    if col not in ['GROUP', 'SHOP_ID', 'SHOP_NM_SHORT', 'ITEM', 'STYLE', 'STYLE NAME']:
                        try:
                            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                        except:
                            pass

        # 기온 데이터 정제
        if not temp_df.empty:
            temp_df = temp_df[
                (temp_df['WEEK KEY'].notna()) & 
                (temp_df['WEEK KEY'] != '') &
                (temp_df['max_temperature'].notna()) &
                (temp_df['min_temperature'].notna())
            ].copy()

        # 날짜 컬럼 파싱
        for df in [sales_df, temp_df, footfall_df]:
            if 'DATE' in df.columns:
                df['DATE'] = pd.to_datetime(df['DATE'], errors='coerce')
                df['YEAR'] = df['DATE'].dt.year
                df['MONTH'] = df['DATE'].dt.month
                df['MONTH_NAME'] = df['DATE'].dt.strftime('%Y-%m')

        return {
            "sales": sales_df,
            "temperature": temp_df,
            "footfall": footfall_df,
            "item_2025": item_2025_df,
            "item_2024": item_2024_df
        }
    except Exception as e:
        st.error(f"CSV 파일 로딩 중 오류가 발생했습니다: {str(e)}")
        return None

@st.cache_data
def get_available_months():
    """사용 가능한 월 목록을 반환합니다."""
    try:
        sales_df = pd.read_csv("discovery sales.csv", encoding='utf-8-sig')
        if 'DATE' in sales_df.columns:
            sales_df['DATE'] = pd.to_datetime(sales_df['DATE'], errors='coerce')
            sales_df['MONTH_NAME'] = sales_df['DATE'].dt.strftime('%Y-%m')
            months = sorted(sales_df['MONTH_NAME'].dropna().unique(), reverse=True)
            return months
        return ["2025-09", "2025-08", "2025-07"]
    except:
        return ["2025-09", "2025-08", "2025-07"]

def get_month_data(data, selected_month):
    """선택된 월의 데이터를 추출합니다."""
    if data is None:
        return None
    
    try:
        # 월별 데이터 필터링
        sales_data = data['sales'][data['sales']['MONTH_NAME'] == selected_month].copy()
        temp_data = data['temperature'][data['temperature']['MONTH_NAME'] == selected_month].copy()
        footfall_data = data['footfall'][data['footfall']['MONTH_NAME'] == selected_month].copy()
        
        return {
            'sales': sales_data,
            'temperature': temp_data,
            'footfall': footfall_data,
            'item_2025': data.get('item_2025', pd.DataFrame()),
            'item_2024': data.get('item_2024', pd.DataFrame()),
            'selected_month': selected_month
        }
    except Exception as e:
        st.error(f"월별 데이터 추출 중 오류: {str(e)}")
        return None

def get_previous_month(selected_month):
    """전월을 계산합니다."""
    try:
        year, month = selected_month.split('-')
        year = int(year)
        month = int(month)
        
        if month > 1:
            return f"{year}-{month-1:02d}"
        else:
            return f"{year-1}-12"
    except:
        return None

def get_two_months_ago(selected_month):
    """2달전을 계산합니다."""
    try:
        year, month = selected_month.split('-')
        year = int(year)
        month = int(month)
        
        if month > 2:
            return f"{year}-{month-2:02d}"
        elif month == 2:
            return f"{year-1}-12"
        else:  # month == 1
            return f"{year-1}-11"
    except:
        return None

def get_same_month_last_year(selected_month):
    """전년 동일 월을 계산합니다."""
    try:
        year, month = selected_month.split('-')
        return f"{int(year)-1}-{month}"
    except:
        return None

def get_previous_month_last_year(selected_month):
    """전년 전월을 계산합니다."""
    try:
        year, month = selected_month.split('-')
        year = int(year) - 1
        month = int(month)
        
        if month > 1:
            return f"{year}-{month-1:02d}"
        else:
            return f"{year-1}-12"
    except:
        return None

def get_two_months_ago_last_year(selected_month):
    """전년 2달전을 계산합니다."""
    try:
        year, month = selected_month.split('-')
        year = int(year) - 1
        month = int(month)
        
        if month > 2:
            return f"{year}-{month-2:02d}"
        elif month == 2:
            return f"{year-1}-12"
        else:  # month == 1
            return f"{year-1}-11"
    except:
        return None

def calculate_month_metrics(month_data):
    """월별 메트릭을 계산합니다."""
    if not month_data or month_data['sales'].empty:
        return {
            'total_sales': 0,
            'total_receipts': 0,
            'total_footfall': 0,
            'conversion_rate': 0,
            'avg_price': 0,
            'avg_temperature': 0,
            'avg_daily_sales': 0,
            'avg_daily_footfall': 0
        }
    
    try:
        sales_df = month_data['sales']
        temp_df = month_data['temperature']
        footfall_df = month_data['footfall']
        
        # 매출 관련 메트릭
        def safe_numeric_sum(series):
            if series.empty:
                return 0
            try:
                numeric_series = pd.to_numeric(series.astype(str).str.replace(',', ''), errors='coerce')
                return numeric_series.sum()
            except:
                return 0
        
        total_sales = safe_numeric_sum(sales_df['TOTAL_SALES'])
        total_receipts = safe_numeric_sum(sales_df['TOTAL_SALE_RECEIPTS'])
        
        # 입객수 계산
        if not footfall_df.empty:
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
            
            total_footfall = sum(store_footfall.values())
        else:
            total_footfall = 0
        
        # 전환율 계산
        conversion_rate = (total_receipts / total_footfall * 100) if total_footfall > 0 else 0
        
        # 평균 객단가
        avg_price = (total_sales / total_receipts) if total_receipts > 0 else 0
        
        # 평균 기온
        if not temp_df.empty and 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
            try:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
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
        
        # 일평균 계산
        unique_days = sales_df['DATE'].nunique() if 'DATE' in sales_df.columns else 1
        avg_daily_sales = total_sales / unique_days if unique_days > 0 else 0
        avg_daily_footfall = total_footfall / unique_days if unique_days > 0 else 0
        
        return {
            'total_sales': total_sales,
            'total_receipts': total_receipts,
            'total_footfall': total_footfall,
            'conversion_rate': conversion_rate,
            'avg_price': avg_price,
            'avg_temperature': avg_temperature,
            'avg_daily_sales': avg_daily_sales,
            'avg_daily_footfall': avg_daily_footfall
        }
    except Exception as e:
        st.error(f"메트릭 계산 중 오류: {str(e)}")
        return {
            'total_sales': 0,
            'total_receipts': 0,
            'total_footfall': 0,
            'conversion_rate': 0,
            'avg_price': 0,
            'avg_temperature': 0,
            'avg_daily_sales': 0,
            'avg_daily_footfall': 0
        }

def display_monthly_kpi_metrics(current_metrics, prev_metrics=None):
    """월별 KPI 메트릭을 표시합니다."""
    st.markdown('<div class="section-header">📊 월별 요약</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="총 매출액 (천원)",
            value=f"{current_metrics['total_sales']/1000:,.0f}",
            delta=f"{(current_metrics['total_sales'] - prev_metrics['total_sales'])/1000:,.0f}" if prev_metrics else None
        )
    
    with col2:
        st.metric(
            label="총 결제건수",
            value=f"{current_metrics['total_receipts']:,.0f}",
            delta=f"{current_metrics['total_receipts'] - prev_metrics['total_receipts']:,.0f}" if prev_metrics else None
        )
    
    with col3:
        st.metric(
            label="총 입객수",
            value=f"{current_metrics['total_footfall']:,.0f}",
            delta=f"{current_metrics['total_footfall'] - prev_metrics['total_footfall']:,.0f}" if prev_metrics else None
        )
    
    with col4:
        st.metric(
            label="전환율 (%)",
            value=f"{current_metrics['conversion_rate']:.1f}",
            delta=f"{current_metrics['conversion_rate'] - prev_metrics['conversion_rate']:.1f}" if prev_metrics else None
        )
    
    # 추가 메트릭
    col5, col6, col7, col8 = st.columns(4)
    
    with col5:
        st.metric(
            label="일평균 매출 (천원)",
            value=f"{current_metrics['avg_daily_sales']/1000:,.0f}",
            delta=f"{(current_metrics['avg_daily_sales'] - prev_metrics['avg_daily_sales'])/1000:,.0f}" if prev_metrics else None
        )
    
    with col6:
        st.metric(
            label="일평균 입객수",
            value=f"{current_metrics['avg_daily_footfall']:,.0f}",
            delta=f"{current_metrics['avg_daily_footfall'] - prev_metrics['avg_daily_footfall']:,.0f}" if prev_metrics else None
        )
    
    with col7:
        st.metric(
            label="평균 객단가 (천원)",
            value=f"{current_metrics['avg_price']/1000:,.0f}",
            delta=f"{(current_metrics['avg_price'] - prev_metrics['avg_price'])/1000:,.0f}" if prev_metrics else None
        )
    
    with col8:
        st.metric(
            label="평균 기온 (°C)",
            value=f"{current_metrics['avg_temperature']:.1f}",
            delta=f"{current_metrics['avg_temperature'] - prev_metrics['avg_temperature']:.1f}" if prev_metrics else None
        )

def display_monthly_store_comparison(month_data, comparison_data, comparison_type):
    """월별 매장 비교 테이블을 표시합니다."""
    st.markdown(f'<div class="section-header">🏪 매장별 월별 분석 - {comparison_type}대비</div>', unsafe_allow_html=True)
    
    if not month_data or month_data['sales'].empty:
        st.info("데이터가 없습니다.")
        return
    
    try:
        # 현재 월 매장별 데이터
        def safe_numeric_agg(series):
            try:
                numeric_series = pd.to_numeric(series.astype(str).str.replace(',', ''), errors='coerce')
                return numeric_series.sum()
            except:
                return 0
        
        current_sales = month_data['sales'].groupby('SHOP_NM_SHORT').agg({
            'TOTAL_SALES': safe_numeric_agg,
            'TOTAL_SALE_RECEIPTS': safe_numeric_agg
        }).reset_index()
        
        # 입객수 데이터 추가
        store_footfall = {}
        if not month_data['footfall'].empty:
            for _, row in month_data['footfall'].iterrows():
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
        
        current_sales['월간입객수'] = current_sales['SHOP_NM_SHORT'].map(store_footfall).fillna(0)
        
        # 비교 데이터가 있는 경우
        if comparison_data and not comparison_data['sales'].empty:
            comparison_sales = comparison_data['sales'].groupby('SHOP_NM_SHORT').agg({
                'TOTAL_SALES': safe_numeric_agg,
                'TOTAL_SALE_RECEIPTS': safe_numeric_agg
            }).reset_index()
            
            # 비교 데이터 입객수
            comparison_footfall = {}
            if not comparison_data['footfall'].empty:
                for _, row in comparison_data['footfall'].iterrows():
                    store_name = row.get('SHOP_NM_SHORT', '')
                    counting_value = row.get('COUNTING', 0)
                    
                    if store_name and pd.notna(counting_value):
                        try:
                            footfall_value = pd.to_numeric(str(counting_value).replace(',', ''), errors='coerce')
                            if not pd.isna(footfall_value) and footfall_value > 0:
                                if store_name not in comparison_footfall:
                                    comparison_footfall[store_name] = 0
                                comparison_footfall[store_name] += footfall_value
                        except:
                            continue
            
            comparison_sales['월간입객수'] = comparison_sales['SHOP_NM_SHORT'].map(comparison_footfall).fillna(0)
            
            # 비교 계산
            current_sales = current_sales.merge(comparison_sales, on='SHOP_NM_SHORT', suffixes=('_현재', '_비교'))
            current_sales['매출증감율'] = ((current_sales['TOTAL_SALES_현재'] - current_sales['TOTAL_SALES_비교']) / current_sales['TOTAL_SALES_비교'] * 100).fillna(0)
            current_sales['입객증감율'] = ((current_sales['월간입객수_현재'] - current_sales['월간입객수_비교']) / current_sales['월간입객수_비교'] * 100).fillna(0)
            current_sales['결제건증감율'] = ((current_sales['TOTAL_SALE_RECEIPTS_현재'] - current_sales['TOTAL_SALE_RECEIPTS_비교']) / current_sales['TOTAL_SALE_RECEIPTS_비교'] * 100).fillna(0)
            
            # 표시용 컬럼 정리
            display_df = pd.DataFrame({
                '매장명': current_sales['SHOP_NM_SHORT'],
                '현재매출(천원)': (current_sales['TOTAL_SALES_현재'] / 1000).round(0),
                '비교매출(천원)': (current_sales['TOTAL_SALES_비교'] / 1000).round(0),
                '매출증감율(%)': current_sales['매출증감율'].round(1),
                '현재월간입객수': current_sales['월간입객수_현재'].round(0),
                '비교월간입객수': current_sales['월간입객수_비교'].round(0),
                '입객증감율(%)': current_sales['입객증감율'].round(1),
                '현재결제건수': current_sales['TOTAL_SALE_RECEIPTS_현재'].round(0),
                '비교결제건수': current_sales['TOTAL_SALE_RECEIPTS_비교'].round(0),
                '결제건증감율(%)': current_sales['결제건증감율'].round(1)
            })
        else:
            # 비교 데이터가 없는 경우
            display_df = pd.DataFrame({
                '매장명': current_sales['SHOP_NM_SHORT'],
                '매출(천원)': (current_sales['TOTAL_SALES'] / 1000).round(0),
                '월간입객수': current_sales['월간입객수'].round(0),
                '결제건수': current_sales['TOTAL_SALE_RECEIPTS'].round(0)
            })
        
        # 테이블 표시
        st.markdown('<div class="data-table">', unsafe_allow_html=True)
        st.dataframe(display_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"매장별 월별 분석 중 오류: {str(e)}")

def display_monthly_sales_trend_chart(month_data, prev_month_data, last_year_data):
    """월별 매출 트렌드 차트를 표시합니다."""
    st.markdown('<div class="section-header">💰 월별 매출 트렌드</div>', unsafe_allow_html=True)
    
    try:
        data = []
        
        # 현재 월
        if month_data and not month_data['sales'].empty:
            def safe_numeric_sum(series):
                try:
                    numeric_series = pd.to_numeric(series.astype(str).str.replace(',', ''), errors='coerce')
                    return numeric_series.sum()
                except:
                    return 0
            
            sales_by_store = month_data['sales'].groupby('SHOP_NM_SHORT')['TOTAL_SALES'].apply(safe_numeric_sum)
            for store, sales in sales_by_store.items():
                data.append({'매장': store, '매출(천원)': sales/1000, '기간': '현재월'})
        
        # 전월
        if prev_month_data and not prev_month_data['sales'].empty:
            sales_by_store = prev_month_data['sales'].groupby('SHOP_NM_SHORT')['TOTAL_SALES'].apply(safe_numeric_sum)
            for store, sales in sales_by_store.items():
                data.append({'매장': store, '매출(천원)': sales/1000, '기간': '전월'})
        
        # 전년동일월
        if last_year_data and not last_year_data['sales'].empty:
            sales_by_store = last_year_data['sales'].groupby('SHOP_NM_SHORT')['TOTAL_SALES'].apply(safe_numeric_sum)
            for store, sales in sales_by_store.items():
                data.append({'매장': store, '매출(천원)': sales/1000, '기간': '전년동일월'})
        
        if data:
            df = pd.DataFrame(data)
            color_map = {
                '현재월': '#4299e1',
                '전월': '#ed8936', 
                '전년동일월': '#48bb78'
            }
            
            fig = px.bar(df, x='매장', y='매출(천원)', color='기간', 
                       title='매장별 월별 매출 비교', barmode='group',
                       color_discrete_map=color_map)
            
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
        st.error(f"매출 트렌드 차트 생성 중 오류: {str(e)}")

def display_monthly_footfall_trend_chart(month_data, prev_month_data, last_year_data):
    """월별 입객수 트렌드 차트를 표시합니다."""
    st.markdown('<div class="section-header">👥 월별 입객수 트렌드</div>', unsafe_allow_html=True)
    
    try:
        data = []
        
        # 현재 월
        if month_data and not month_data['footfall'].empty:
            store_footfall = {}
            for _, row in month_data['footfall'].iterrows():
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
            
            for store_name, total_footfall in store_footfall.items():
                data.append({'매장': store_name, '입객수': total_footfall, '기간': '현재월'})
        
        # 전월
        if prev_month_data and not prev_month_data['footfall'].empty:
            store_footfall = {}
            for _, row in prev_month_data['footfall'].iterrows():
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
            
            for store_name, total_footfall in store_footfall.items():
                data.append({'매장': store_name, '입객수': total_footfall, '기간': '전월'})
        
        # 전년동일월
        if last_year_data and not last_year_data['footfall'].empty:
            store_footfall = {}
            for _, row in last_year_data['footfall'].iterrows():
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
            
            for store_name, total_footfall in store_footfall.items():
                data.append({'매장': store_name, '입객수': total_footfall, '기간': '전년동일월'})
        
        if data:
            df = pd.DataFrame(data)
            color_map = {
                '현재월': '#4299e1',
                '전월': '#ed8936', 
                '전년동일월': '#48bb78'
            }
            
            fig = px.bar(df, x='매장', y='입객수', color='기간', 
                       title='매장별 월별 입객수 비교', barmode='group',
                       color_discrete_map=color_map)
            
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
        st.error(f"입객수 트렌드 차트 생성 중 오류: {str(e)}")

def display_monthly_temperature_chart(month_data, prev_month_data, two_months_ago_data, 
                                     last_year_data, prev_month_last_year_data, two_months_ago_last_year_data, selected_month):
    """월별 기온 차트를 표시합니다."""
    st.markdown('<div class="section-header">🌡️ 월별 기온 분석</div>', unsafe_allow_html=True)
    
    try:
        data = []
        
        # 현재 월 (선택월로 표기)
        if month_data and not month_data['temperature'].empty:
            temp_df = month_data['temperature']
            if 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temp = avg_temps.mean()
                    data.append({'월': f'{selected_month}월(선택월)', '평균기온': avg_temp, '순서': 0, '연도': '2025년'})
        
        # 전월
        if prev_month_data and not prev_month_data['temperature'].empty:
            temp_df = prev_month_data['temperature']
            if 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temp = avg_temps.mean()
                    prev_month_name = prev_month_data.get('selected_month', '전월')
                    data.append({'월': f'{prev_month_name}월', '평균기온': avg_temp, '순서': 1, '연도': '2025년'})
        
        # 2달전
        if two_months_ago_data and not two_months_ago_data['temperature'].empty:
            temp_df = two_months_ago_data['temperature']
            if 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temp = avg_temps.mean()
                    two_months_ago_name = two_months_ago_data.get('selected_month', '2달전')
                    data.append({'월': f'{two_months_ago_name}월', '평균기온': avg_temp, '순서': 2, '연도': '2025년'})
        
        # 전년동일월
        if last_year_data and not last_year_data['temperature'].empty:
            temp_df = last_year_data['temperature']
            if 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temp = avg_temps.mean()
                    last_year_month_name = last_year_data.get('selected_month', '전년동일월')
                    data.append({'월': f'{last_year_month_name}월', '평균기온': avg_temp, '순서': 3, '연도': '2024년'})
        
        # 전년전월
        if prev_month_last_year_data and not prev_month_last_year_data['temperature'].empty:
            temp_df = prev_month_last_year_data['temperature']
            if 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temp = avg_temps.mean()
                    prev_month_last_year_name = prev_month_last_year_data.get('selected_month', '전년전월')
                    data.append({'월': f'{prev_month_last_year_name}월', '평균기온': avg_temp, '순서': 4, '연도': '2024년'})
        
        # 전년2달전
        if two_months_ago_last_year_data and not two_months_ago_last_year_data['temperature'].empty:
            temp_df = two_months_ago_last_year_data['temperature']
            if 'max_temperature' in temp_df.columns and 'min_temperature' in temp_df.columns:
                max_temps = pd.to_numeric(temp_df['max_temperature'], errors='coerce')
                min_temps = pd.to_numeric(temp_df['min_temperature'], errors='coerce')
                valid_data = ~(pd.isna(max_temps) | pd.isna(min_temps))
                if valid_data.any():
                    avg_temps = (max_temps[valid_data] + min_temps[valid_data]) / 2
                    avg_temp = avg_temps.mean()
                    two_months_ago_last_year_name = two_months_ago_last_year_data.get('selected_month', '전년2달전')
                    data.append({'월': f'{two_months_ago_last_year_name}월', '평균기온': avg_temp, '순서': 5, '연도': '2024년'})
        
        if data:
            df = pd.DataFrame(data)
            
            # 순서대로 정렬
            df = df.sort_values('순서')
            
            # 꺾은선 그래프와 막대 그래프를 함께 표시
            from plotly.subplots import make_subplots
            
            # 서브플롯 생성 (2개 행, 1개 열)
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('월별 평균기온 꺾은선 그래프', '월별 평균기온 막대 그래프'),
                vertical_spacing=0.1
            )
            
            # 꺾은선 그래프 (상단)
            fig.add_trace(
                go.Scatter(
                    x=df['월'], 
                    y=df['평균기온'],
                    mode='lines+markers',
                    name='기온 트렌드',
                    line=dict(width=4, color='#4299e1'),
                    marker=dict(size=10, color='#4299e1'),
                    showlegend=False
                ),
                row=1, col=1
            )
            
            # 막대 그래프 (하단) - 연도별로 색상 구분
            colors = ['#4299e1' if year == '2025년' else '#ed8936' for year in df['연도']]
            fig.add_trace(
                go.Bar(
                    x=df['월'], 
                    y=df['평균기온'],
                    name='기온 비교',
                    marker_color=colors,
                    showlegend=False
                ),
                row=2, col=1
            )
            
            # 레이아웃 설정
            fig.update_layout(
                title_font_size=18,
                title_font_color='#2d3748',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(family="Arial", size=12),
                height=800
            )
            
            # X축 설정
            fig.update_xaxes(title_text="월", row=1, col=1)
            fig.update_xaxes(title_text="월", row=2, col=1)
            
            # Y축 설정
            fig.update_yaxes(title_text="평균기온 (°C)", row=1, col=1)
            fig.update_yaxes(title_text="평균기온 (°C)", row=2, col=1)
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("기온 데이터가 없습니다.")
            
    except Exception as e:
        st.error(f"기온 차트 생성 중 오류: {str(e)}")

def generate_monthly_analysis(current_metrics, prev_metrics, last_year_metrics):
    """월별 종합 분석을 생성합니다."""
    st.markdown('<div class="ai-section">', unsafe_allow_html=True)
    st.markdown('<h2 style="color: white; text-align: center; margin-bottom: 2rem;">📊 월별 종합 분석</h2>', unsafe_allow_html=True)
    
    try:
        # 1. 핵심 인사이트
        st.markdown("### 🔍 핵심 인사이트")
        
        # 매출 분석
        if prev_metrics:
            sales_change = current_metrics['total_sales'] - prev_metrics['total_sales']
            sales_change_pct = (sales_change / prev_metrics['total_sales'] * 100) if prev_metrics['total_sales'] > 0 else 0
            
            if sales_change_pct > 10:
                st.success(f"✅ 매출이 전월 대비 {sales_change_pct:+.1f}% 증가하여 긍정적인 성장세를 보이고 있습니다.")
            elif sales_change_pct < -10:
                st.warning(f"⚠️ 매출이 전월 대비 {sales_change_pct:+.1f}% 감소하여 주의가 필요합니다.")
            else:
                st.info(f"📊 매출이 전월 대비 {sales_change_pct:+.1f}%로 안정적인 수준을 유지하고 있습니다.")
        
        # 입객수 분석
        if prev_metrics:
            footfall_change = current_metrics['total_footfall'] - prev_metrics['total_footfall']
            footfall_change_pct = (footfall_change / prev_metrics['total_footfall'] * 100) if prev_metrics['total_footfall'] > 0 else 0
            
            if footfall_change_pct > 15:
                st.success(f"✅ 입객수가 전월 대비 {footfall_change_pct:+.1f}% 증가하여 고객 유입이 활발합니다.")
            elif footfall_change_pct < -15:
                st.warning(f"⚠️ 입객수가 전월 대비 {footfall_change_pct:+.1f}% 감소하여 고객 유입 개선이 필요합니다.")
            else:
                st.info(f"📊 입객수가 전월 대비 {footfall_change_pct:+.1f}%로 안정적인 수준입니다.")
        
        # 2. 성과 분석
        st.markdown("### 📈 월별 성과 분석")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("총 매출", f"{current_metrics['total_sales']:,.0f}원")
        with col2:
            st.metric("총 입객수", f"{current_metrics['total_footfall']:,.0f}명")
        with col3:
            st.metric("전환율", f"{current_metrics['conversion_rate']:.1f}%")
        
        # 3. 개선 권장사항
        st.markdown("### 💡 개선 권장사항")
        
        recommendations = []
        
        # 전환율 기반 권장사항
        if current_metrics['conversion_rate'] < 10:
            recommendations.append("• **전환율 개선**: 고객 상담 서비스 강화 및 상품 진열 개선")
        elif current_metrics['conversion_rate'] > 15:
            recommendations.append("• **전환율 유지**: 현재 우수한 전환율을 유지하기 위한 고객 서비스 지속")
        
        # 입객수 기반 권장사항
        if prev_metrics:
            footfall_change_pct = (footfall_change / prev_metrics['total_footfall'] * 100) if prev_metrics['total_footfall'] > 0 else 0
            if footfall_change_pct < -15:
                recommendations.append("• **고객 유입 증대**: 마케팅 활동 강화 및 이벤트 기획")
            elif footfall_change_pct > 15:
                recommendations.append("• **고객 유입 유지**: 현재 좋은 고객 유입을 유지하기 위한 서비스 품질 관리")
        
        if recommendations:
            for rec in recommendations:
                st.write(rec)
        else:
            st.info("현재 성과가 양호하여 특별한 개선사항이 없습니다.")
        
    except Exception as e:
        st.error(f"월별 분석 생성 중 오류: {str(e)}")
    
    st.markdown('</div>', unsafe_allow_html=True)

def main():
    # 메인 헤더
    st.markdown('<h1 class="main-header">📊 DX 피플카운팅 월별 분석</h1>', unsafe_allow_html=True)
    
    # 데이터 로드
    data = load_csv_data()
    if data is None:
        st.error("데이터를 로드할 수 없습니다.")
        return
    
    # 사이드바 필터
    st.sidebar.header("🔍 필터 옵션")
    
    # 월 선택
    available_months = get_available_months()
    selected_month = st.sidebar.selectbox("월 선택", available_months, index=0)
    
    # 매장 선택
    stores = ["전체", "타임스퀘어영등포", "스타필드하남", "스타필드수원", "스타필드고양"]
    selected_store = st.sidebar.selectbox("매장 선택", stores, index=0)
    
    # 필터된 데이터 표시
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**선택된 조건:**")
    st.sidebar.markdown(f"- 월: {selected_month}")
    st.sidebar.markdown(f"- 매장: {selected_store}")
    
    # 월별 데이터 추출
    month_data = get_month_data(data, selected_month)
    if not month_data:
        st.error(f"{selected_month} 월 데이터를 찾을 수 없습니다.")
        return
    
    # 비교 데이터 추출
    prev_month = get_previous_month(selected_month)
    two_months_ago = get_two_months_ago(selected_month)
    last_year_month = get_same_month_last_year(selected_month)
    prev_month_last_year = get_previous_month_last_year(selected_month)
    two_months_ago_last_year = get_two_months_ago_last_year(selected_month)
    
    prev_month_data = get_month_data(data, prev_month) if prev_month else None
    two_months_ago_data = get_month_data(data, two_months_ago) if two_months_ago else None
    last_year_data = get_month_data(data, last_year_month) if last_year_month else None
    prev_month_last_year_data = get_month_data(data, prev_month_last_year) if prev_month_last_year else None
    two_months_ago_last_year_data = get_month_data(data, two_months_ago_last_year) if two_months_ago_last_year else None
    
    # 메트릭 계산
    current_metrics = calculate_month_metrics(month_data)
    prev_metrics = calculate_month_metrics(prev_month_data) if prev_month_data else None
    last_year_metrics = calculate_month_metrics(last_year_data) if last_year_data else None
    
    # 1. 월별 요약
    display_monthly_kpi_metrics(current_metrics, prev_metrics)
    
    # 2. 매장별 월별 분석
    display_monthly_store_comparison(month_data, prev_month_data, "전월")
    display_monthly_store_comparison(month_data, last_year_data, "전년")
    
    # 구분선
    st.markdown('<hr style="margin: 2rem 0;">', unsafe_allow_html=True)
    
    # 3. 차트
    display_monthly_sales_trend_chart(month_data, prev_month_data, last_year_data)
    display_monthly_footfall_trend_chart(month_data, prev_month_data, last_year_data)
    display_monthly_temperature_chart(month_data, prev_month_data, two_months_ago_data, 
                                     last_year_data, prev_month_last_year_data, two_months_ago_last_year_data, selected_month)
    
    # 4. 종합 분석
    st.markdown("---")
    st.markdown('<div class="section-header">📊 월별 종합 분석</div>', unsafe_allow_html=True)
    
    if st.button("📊 월별 종합 분석 실행", key=f"monthly_analysis_{selected_month}"):
        generate_monthly_analysis(current_metrics, prev_metrics, last_year_metrics)

if __name__ == "__main__":
    main()
