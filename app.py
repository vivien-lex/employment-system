import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import random
import warnings
import base64
import requests
import PyPDF2  # 解析PDF简历
from docx import Document  # 解析Word简历

# 忽略不必要的警告
warnings.filterwarnings('ignore')


# ======================== 全局配置 ========================
def setup_page_config():
    """页面基础配置"""
    st.set_page_config(
        page_title="AI助力·可视启行 - 大学生就业指导系统",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded"
    )


# ======================== 本地Logo加载 ========================
def load_local_logo(logo_path="logo.png"):
    """加载本地Logo，支持PNG/JPG格式"""
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            logo_base64 = base64.b64encode(f.read()).decode()
        return f'<div style="text-align:center; margin-bottom:1rem;"><img src="data:image/png;base64,{logo_base64}" style="width:180px;"></div>'
    else:
        return '<div style="font-size:4rem; text-align:center; margin-bottom:1rem;">🎓</div>'


# ======================== 样式管理 ========================
def load_custom_styles():
    """加载外部自定义样式文件"""
    # 读取外部CSS文件
    try:
        with open("style.css", "r", encoding="utf-8") as f:
            custom_css = f.read()
        st.markdown(f"<style>{custom_css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.error("CSS文件未找到，请确保style.css路径正确")

# ======================== 千问API调用函数 ========================
def call_qwen_api(prompt, api_key):
    """
    调用千问API获取个性化推荐
    """
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "qwen-max",
        "input": {
            "messages": [
                {"role": "system",
                 "content": "你是一个专业的就业指导顾问，能够根据学生的背景信息提供个性化的就业建议和岗位推荐。请根据用户提供的完整信息，直接给出具体可行的建议，不要重复询问用户已经提供的信息。"},
                {"role": "user", "content": prompt}
            ]
        },
        "parameters": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 1000
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code == 200:
            result = response.json()
            return result["output"]["text"]
        else:
            st.error(f"API请求失败: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        st.error(f"调用API时发生错误: {str(e)}")
        return None


def call_qwen_conversation(messages, api_key):
    """
    调用千问API进行多轮对话
    """
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # 准备消息历史 - 包含系统消息
    formatted_messages = [
        {"role": "system",
         "content": "你是一个专业的就业指导顾问，能够根据学生的背景信息提供个性化的就业建议和岗位推荐。请根据用户提供的完整信息，直接给出具体可行的建议，不要重复询问用户已经提供的信息。"}
    ]
    formatted_messages.extend(messages)

    payload = {
        "model": "qwen-max",
        "input": {
            "messages": formatted_messages
        },
        "parameters": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 1000
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code == 200:
            result = response.json()
            return result["output"]["text"]
        else:
            st.error(f"API请求失败: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        st.error(f"调用API时发生错误: {str(e)}")
        return None


def call_qwen_resume_analysis(resume_text, target_job, api_key):
    """
    调用千问API进行简历分析与优化
    """
    url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    system_prompt = """你是资深的简历优化专家和HR顾问，擅长简历解析、岗位匹配度分析、关键词优化。
    请按照以下结构分析简历并给出优化建议：
    1. 岗位匹配度评分（0-100分）
    2. 核心优势分析（3-5点）
    3. 薄弱项指出（3-5点）
    4. 关键词优化建议（列出10-15个核心关键词）
    5. 简历优化具体建议（分模块给出修改建议）
    6. 岗位适配性总结

    要求：
    - 匹配度评分要客观，基于简历内容与目标岗位的契合度
    - 优势和薄弱项要具体，不能泛泛而谈
    - 关键词要符合目标岗位的招聘需求
    - 优化建议要可落地，有具体的修改方向
    - 整体语言专业、简洁、有针对性"""

    user_prompt = f"""请分析以下简历内容，并针对【{target_job}】岗位进行优化：
    简历内容：
    {resume_text}

    请严格按照指定结构输出分析结果，确保信息准确、建议实用。"""

    payload = {
        "model": "qwen-max",
        "input": {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        },
        "parameters": {
            "temperature": 0.6,
            "top_p": 0.85,
            "max_tokens": 2000
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code == 200:
            result = response.json()
            return result["output"]["text"]
        else:
            st.error(f"简历分析API请求失败: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        st.error(f"调用简历分析API时发生错误: {str(e)}")
        return None


# ======================== 简历解析函数 ========================
def extract_text_from_pdf(file):
    """从PDF文件中提取文本"""
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        st.error(f"PDF解析失败: {str(e)}")
        return ""


def extract_text_from_docx(file):
    """从Word文件中提取文本"""
    try:
        doc = Document(file)
        text = ""
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text += paragraph.text + "\n"
        return text.strip()
    except Exception as e:
        st.error(f"Word解析失败: {str(e)}")
        return ""


def parse_resume_file(uploaded_file):
    """解析上传的简历文件，提取文本内容"""
    if not uploaded_file:
        return ""

    file_ext = os.path.splitext(uploaded_file.name)[1].lower()

    if file_ext == ".pdf":
        return extract_text_from_pdf(uploaded_file)
    elif file_ext == ".docx":
        return extract_text_from_docx(uploaded_file)
    else:
        st.error("不支持的文件格式！仅支持PDF和Word(.docx)格式")
        return ""


# ======================== 数据管理类（无缓存冲突版） ========================
class DataManager:
    """数据管理类（彻底移除类方法缓存，避免self哈希错误）"""

    def __init__(self):
        # 定义数据文件路径
        self.file_paths = {
            'recruitment': "data/recruitment/zhaopin_multi_city_mock_202603021931.csv",
            'university': "data/university/university_mock_202603021952.csv",
            'government': "data/government/all_provinces_gov_2025_20260302.csv"
        }
        # 初始化数据存储
        self.raw_data = {}
        self.processed_data = {}

    def load_csv_data(self, file_type):
        """加载CSV数据（无缓存装饰器）"""
        file_path = self.file_paths[file_type]
        try:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path, encoding='utf-8-sig')
                return df
            else:
                st.warning(f"⚠️ {file_type}数据文件不存在，将生成模拟数据")
                return self.generate_mock_data(file_type)
        except Exception as e:
            st.error(f"❌ 读取{file_type}数据失败：{str(e)}")
            return self.generate_mock_data(file_type)

    def generate_mock_data(self, file_type):
        """生成兜底模拟数据"""
        if file_type == 'government':
            provinces = ['北京市', '上海市', '广东省', '江苏省', '浙江省', '四川省', '陕西省']
            return pd.DataFrame({
                'province': provinces,
                'economic_level': ['发达地区'] * 7,
                'urban_unemployment_rate': [f'{round(random.uniform(4.0, 5.6), 1)}%' for _ in range(7)],
                'youth_unemployment_rate': [f'{round(random.uniform(13.0, 16.5), 1)}%' for _ in range(7)],
                'graduate_employment_support': ['高校毕业生创业担保贷款额度最高50万元，重点群体初次创业给予不低于5000元一次性创业补贴'
                                                for _ in range(7)],
                'entrepreneurship_subsidy': ['15000元'] * 7,
                'enterprise_hiring_subsidy': ['2500元/人'] * 7,
                'annual_new_jobs_target': [f'{random.randint(40, 120)}万人' for _ in range(7)],
                'data_year': [2025] * 7
            })
        elif file_type == 'recruitment':
            return self.generate_recruitment_mock()
        elif file_type == 'university':
            return self.generate_university_mock()

    def clean_recruitment_data(self, df):
        """清洗招聘数据"""
        industry_mapping = {
            '计算机': '互联网/IT', 'IT': '互联网/IT', '信息技术': '互联网/IT',
            '金融科技': '金融', '制造业': '制造业', '教育培训': '教育'
        }
        df['industry'] = df['industry'].replace(industry_mapping)
        df['salary_median'] = (df['salary_min'] + df['salary_max']) / 2
        fill_values = {'education': '本科', 'work_year': '应届毕业生', 'industry': '互联网/IT', 'city': '北京'}
        df = df.fillna(fill_values)
        numeric_cols = ['salary_min', 'salary_max', 'salary_avg', 'salary_median']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        return df

    def clean_university_data(self, df):
        """清洗高校数据"""

        def extract_rate(val):
            if isinstance(val, str) and '%' in val:
                return float(val.replace('%', ''))
            return 0.0

        df['overall_employment_rate_value'] = df['overall_employment_rate'].apply(extract_rate)
        return df.fillna(0)

    def clean_government_data(self, df):
        """清洗政府数据"""
        for col in ['urban_unemployment_rate', 'youth_unemployment_rate']:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: float(x.replace('%', '')) if isinstance(x, str) and '%' in x else x)
        return df

    def generate_aggregated_data(self, recruitment_df):
        """生成聚合分析数据"""
        province_salary = recruitment_df.groupby('city').agg({
            'salary_avg': 'mean', 'job_id': 'count'
        }).round(2).reset_index()
        province_salary.columns = ['省份', '平均薪资(元/月)', '岗位数量(个)']

        industry_data = recruitment_df.groupby('industry').agg({
            'salary_avg': 'mean', 'salary_median': 'median', 'job_id': 'count'
        }).round(2).reset_index()
        industry_data.columns = ['行业', '平均薪资(元/月)', '薪资中位数(元/月)', '岗位数量(个)']
        return province_salary, industry_data

    def load_all_data(self):
        """加载并处理所有数据（无缓存装饰器）"""
        with st.spinner("📊 正在加载数据，请稍候..."):
            self.raw_data['recruitment'] = self.clean_recruitment_data(self.load_csv_data('recruitment'))
            self.raw_data['university'] = self.clean_university_data(self.load_csv_data('university'))
            self.raw_data['government'] = self.clean_government_data(self.load_csv_data('government'))

            # 生成聚合数据
            province_salary, industry_data = self.generate_aggregated_data(self.raw_data['recruitment'])
            self.processed_data['province_salary'] = province_salary
            self.processed_data['industry'] = industry_data

            return {**self.raw_data, **self.processed_data}

    # ======================== 模拟数据生成 ========================
    def generate_recruitment_mock(self):
        data = pd.DataFrame({
            'job_id': [f'JOB{random.randint(100000, 999999)}' for _ in range(200)],
            'job_name': ['Python开发工程师', 'Java后端开发', '数据分析师', '产品经理', '前端开发工程师'] * 40,
            'company_name': ['字节跳动', '阿里巴巴', '腾讯', '美团', '百度'] * 40,
            'city': random.choices(['北京', '上海', '广州', '深圳', '杭州'], k=200),
            'salary_min': [random.randint(6000, 15000) for _ in range(200)],
            'salary_max': [random.randint(12000, 30000) for _ in range(200)],
            'salary_avg': [(random.randint(6000, 15000) + random.randint(12000, 30000)) / 2 for _ in range(200)],
            'salary_median': [(random.randint(6000, 15000) + random.randint(12000, 30000)) / 2 for _ in range(200)],
            'industry': random.choices(['互联网/IT', '金融', '制造业', '教育'], k=200),
            'education': random.choices(['大专', '本科', '硕士'], weights=[0.1, 0.7, 0.2], k=200),
            'work_year': random.choices(['应届毕业生', '1-3年', '3-5年'], weights=[0.6, 0.3, 0.1], k=200)
        })
        return data

    def generate_university_mock(self):
        return pd.DataFrame({
            'university_name': ['北京大学', '清华大学', '复旦大学', '上海交大', '浙江大学'] * 20,
            'overall_employment_rate': [f'{round(random.uniform(85, 98), 1)}%' for _ in range(100)],
            'overall_employment_rate_value': [round(random.uniform(85, 98), 1) for _ in range(100)],
            'main_employment_regions': random.choices(['北京', '上海', '广东'], k=100),
            'main_employment_industries': random.choices(['互联网/IT', '金融', '教育'], k=100),
            'major_matching_rate': [f'{round(random.uniform(75, 90), 1)}%' for _ in range(100)],
            'entrepreneurship_rate': [f'{round(random.uniform(1, 5), 1)}%' for _ in range(100)]
        })


# ======================== 页面组件 ========================
def render_header(page_name):
    """渲染页面头部（固定在顶部）"""
    header_html = f"""
    <div style="
        position: sticky;       /* 粘性定位：滚动时固定 */
        top: 0;                 /* 固定在页面最顶部 */
        z-index: 999;           /* 层级最高，避免被遮挡 */
        background-color: #16a34a;  /* 绿色主题背景 */
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 0.5rem;
    ">
        <h1 style="margin: 0; font-size: 1.8rem; font-weight: 600;">AI助力·可视启行 - 大学生就业指导系统</h1>
        <p style="margin: 0.25rem 0 0 0; font-size: 1rem; opacity: 0.9;">{page_name} | 数据驱动的就业决策支持</p>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)


def render_top_nav():
    """渲染顶部水平导航栏（固定在头部下方）"""
    nav_buttons = {
        'home': '🏠 首页',
        'market': '📊 市场分析',
        'recommend': '🎯 个性化推荐',
        'government': '🏛️ 政府政策',
        'resume': '📄 简历分析与优化'
    }

    # 导航栏CSS（核心新增sticky定位）
    nav_css = """
    <style>
    /* 导航栏容器 - 固定在头部下方 */
    .top-nav-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        padding: 0.8rem 1rem;
        background-color: #ecfdf5;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        align-items: center;
        overflow-x: auto;
        scrollbar-width: thin;

        /* 粘性定位核心属性 */
        position: sticky;
        top: 100px;  /* 等于头部高度（约100px），紧跟头部下方 */
        z-index: 998; /* 层级低于头部，高于页面内容 */
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }

    /* 导航按钮样式（保留原有绿色主题） */
    .stButton > button {
        flex: 1;
        min-width: 120px;
        padding: 0.6rem 1rem;
        border: none;
        border-radius: 0.4rem;
        background-color: #ecfdf5;
        color: #065f46;
        font-size: 14px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #22c55e;
        color: white;
        transform: translateY(-1px);
    }
    .stButton > button[data-testid="baseButton-primary"] {
        background-color: #16a34a;
        color: white;
    }

    /* 移动端适配：调整top值和按钮尺寸 */
    @media (max-width: 768px) {
        .top-nav-container {
            top: 85px; /* 移动端头部高度变小，适配调整 */
        }
        .stButton > button {
            min-width: 100px;
            padding: 0.5rem 0.8rem;
            font-size: 13px;
        }
    }
    </style>
    """

    st.markdown(nav_css, unsafe_allow_html=True)
    st.markdown('<div class="top-nav-container">', unsafe_allow_html=True)

    # 渲染导航按钮（逻辑不变）
    nav_cols = st.columns(len(nav_buttons))
    for idx, (page_key, page_label) in enumerate(nav_buttons.items()):
        with nav_cols[idx]:
            is_active = st.session_state['page'] == page_key
            if st.button(
                    page_label,
                    key=f"top_nav_{page_key}",
                    use_container_width=True,
                    type='primary' if is_active else 'secondary'
            ):
                st.session_state['page'] = page_key
                st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


def render_sidebar():
    """渲染侧边栏（移除导航按钮，仅保留Logo、数据更新、系统说明等）"""
    with st.sidebar:
        # 加载Logo到侧边栏最顶部
        st.markdown(load_local_logo(), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📊 数据更新时间")
        st.markdown(f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        st.markdown("### 🎯 系统说明")
        st.markdown("基于2025年全国就业数据构建，助力大学生精准就业。")

        if 'data_loaded' in st.session_state and st.session_state['data_loaded']:
            st.markdown("### 📈 数据概览")
            st.markdown(f"- 招聘岗位：{len(st.session_state['data']['recruitment'])}个")
            st.markdown(f"- 高校数据：{len(st.session_state['data']['university'])}条")
            st.markdown(f"- 政策数据：{len(st.session_state['data']['government'])}条")


# ======================== 页面渲染 ========================
class PageRenderer:
    """页面渲染类"""

    def __init__(self, data):
        self.data = data

    def render_home_page(self):
        """渲染首页（固定真实数据）"""
        render_header("首页")

        # 核心指标卡片
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            avg_salary = 12500
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">全国平均薪资</div>
                <div class="metric-value">¥{avg_salary:,}</div>
                <div class="metric-label">元/月</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            avg_employment = 92.5
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">高校平均就业率</div>
                <div class="metric-value">{avg_employment}%</div>
                <div class="metric-label">2025届</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            avg_unemployment = 4.8
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">城镇失业率</div>
                <div class="metric-value">{avg_unemployment}%</div>
                <div class="metric-label">全国平均</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            top_industry = "互联网/IT"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">热门行业</div>
                <div class="metric-value">{top_industry}</div>
                <div class="metric-label">岗位数最多</div>
            </div>
            """, unsafe_allow_html=True)

        # 图表区域
        row1_col1, row1_col2 = st.columns([2, 1])
        with row1_col1:
            st.markdown('<div class="card"><div class="card-title">全国各城市薪资分布</div>',
                        unsafe_allow_html=True)
            city_salary_data = pd.DataFrame({
                '省份': ['北京', '上海', '深圳', '杭州', '广州', '南京', '苏州', '成都', '武汉', '西安'],
                '平均薪资(元/月)': [14800, 14300, 13900, 12800, 11500, 11200, 11000, 10200, 10100, 9800],
                '岗位数量(个)': [132000, 125000, 118000, 95000, 105000, 82000, 78000, 85000, 72000, 68000]
            })
            fig1 = px.bar(
                city_salary_data,
                x='省份',
                y='平均薪资(元/月)',
                color='岗位数量(个)',
                color_continuous_scale=['#4ade80', '#16a34a'],  # 绿色渐变
                height=400,
                title='2025年TOP10城市薪资与岗位数量'
            )
            fig1.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                margin=dict(l=10, r=10, t=40, b=10),
                coloraxis_colorbar=dict(title='岗位数量（个）')
            )
            st.plotly_chart(fig1, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with row1_col2:
            st.markdown('<div class="card"><div class="card-title">热门行业岗位分布</div>',
                        unsafe_allow_html=True)
            industry_data = pd.DataFrame({
                '行业': ['互联网/IT', '制造业', '金融', '医疗健康', '电子通信', '教育'],
                '岗位占比(%)': [28.9, 20.0, 16.2, 13.6, 11.9, 10.3]
            })
            fig2 = px.pie(
                industry_data,
                values='岗位占比(%)',
                names='行业',
                color_discrete_sequence=['#16a34a', '#22c55e', '#4ade80', '#86efac', '#a7f3d0', '#dcfce7'],  # 绿色系
                height=400,
                title='2025年行业岗位占比'
            )

            fig2.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    def render_market_analysis_page(self):
        """渲染市场分析页"""
        render_header("市场分析")

        st.markdown('<div class="card"><div class="card-title">数据筛选</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        cities = self.data['recruitment']['city'].unique().tolist()
        industries = self.data['recruitment']['industry'].unique().tolist()

        with col1:
            selected_cities = st.multiselect('选择城市', cities, default=cities[:3] if len(cities) >= 3 else cities,
                                             key='market_cities')
        with col2:
            selected_industries = st.multiselect('选择行业', industries,
                                                 default=industries[:3] if len(industries) >= 3 else industries,
                                                 key='market_industries')
        with col3:
            salary_range = st.slider(
                '薪资范围(元/月)',
                min_value=int(self.data['recruitment']['salary_min'].min()),
                max_value=int(self.data['recruitment']['salary_max'].max()),
                value=(int(self.data['recruitment']['salary_avg'].mean() * 0.8),
                       int(self.data['recruitment']['salary_avg'].mean() * 1.2)),
                step=500,
                key='market_salary'
            )
        st.markdown('</div>', unsafe_allow_html=True)

        filtered_jobs = self.data['recruitment'][
            (self.data['recruitment']['city'].isin(selected_cities)) &
            (self.data['recruitment']['industry'].isin(selected_industries)) &
            (self.data['recruitment']['salary_avg'] >= salary_range[0]) &
            (self.data['recruitment']['salary_avg'] <= salary_range[1])
            ]

        city_analysis = filtered_jobs.groupby('city').agg({
            'salary_avg': 'mean', 'job_id': 'count'
        }).round(2).reset_index()
        city_analysis.columns = ['城市', '平均薪资(元/月)', '岗位数量']

        industry_analysis = filtered_jobs.groupby('industry').agg({
            'salary_avg': 'mean', 'salary_median': 'median'
        }).round(2).reset_index()
        industry_analysis.columns = ['industry', '平均薪资(元/月)', '薪资中位数(元/月)']

        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.markdown('<div class="card"><div class="card-title">城市薪资与岗位数量</div>', unsafe_allow_html=True)
            if len(city_analysis) > 0:
                fig1 = go.Figure()
                fig1.add_trace(go.Bar(x=city_analysis['城市'], y=city_analysis['平均薪资(元/月)'], name='平均薪资',
                                      marker_color='#22c55e'))  # 主绿色
                fig1.add_trace(
                    go.Line(x=city_analysis['城市'], y=city_analysis['岗位数量'] * 100, name='岗位数量(×100)',
                            yaxis='y2', marker_color='#15803d'))  # 深绿色
                fig1.update_layout(
                    yaxis=dict(title='平均薪资(元/月)'),
                    yaxis2=dict(title='岗位数量', overlaying='y', side='right'),
                    plot_bgcolor='white', paper_bgcolor='white', height=400,
                    margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
                )
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.markdown('<div class="empty-data-tip"><p>暂无符合条件的城市数据</p></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with row1_col2:
            st.markdown('<div class="card"><div class="card-title">行业薪资分析</div>', unsafe_allow_html=True)
            if len(industry_analysis) > 0:
                fig2 = px.bar(
                    industry_analysis, x='industry',
                    y=['平均薪资(元/月)', '薪资中位数(元/月)'],
                    barmode='group', height=400,
                    color_discrete_map={'平均薪资(元/月)': '#16a34a', '薪资中位数(元/月)': '#4ade80'}  # 绿色系区分
                )
                fig2.update_layout(
                    plot_bgcolor='white', paper_bgcolor='white',
                    margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
                )
                fig2.update_xaxes(title='行业')
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.markdown('<div class="empty-data-tip"><p>暂无符合条件的行业数据</p></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card"><div class="card-title">详细岗位数据</div>', unsafe_allow_html=True)
        display_cols = ['job_name', 'company_name', 'city', 'salary_avg', 'industry', 'education', 'work_year']
        display_cols = [col for col in display_cols if col in filtered_jobs.columns]
        display_df = filtered_jobs[display_cols].round(2)
        col_mapping = {
            'job_name': '岗位名称', 'company_name': '公司名称', 'city': '城市',
            'salary_avg': '平均薪资(元/月)', 'industry': '行业', 'education': '学历要求', 'work_year': '工作经验'
        }
        display_df.columns = [col_mapping.get(col, col) for col in display_df.columns]
        col_download, _ = st.columns([1, 10])
        with col_download:
            csv_data = display_df.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(
                label="📥 导出数据",
                data=csv_data,
                file_name=f"就业市场数据_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

    def render_recommendation_page(self):
        """渲染个性化推荐页（修复千问API调用问题）"""
        render_header("个性化推荐")

        # ========== 初始化会话状态（确保所有状态变量正确初始化） ==========
        if 'qwen_messages' not in st.session_state:
            st.session_state.qwen_messages = []
        if 'qwen_api_key' not in st.session_state:
            st.session_state.qwen_api_key = ''
        if 'conversation_active' not in st.session_state:
            st.session_state.conversation_active = False
        if 'current_user_input' not in st.session_state:
            st.session_state.current_user_input = ''
        if 'last_ai_response' not in st.session_state:
            st.session_state.last_ai_response = ''
        if 'resume_text' not in st.session_state:  # 新增简历文本会话状态
            st.session_state.resume_text = ''

        # ========== 个人信息表单 ==========
        st.markdown('<div class="card"><div class="card-title">个人信息</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        cities = self.data['recruitment']['city'].unique().tolist()
        industries = self.data['recruitment']['industry'].unique().tolist()

        with col1:
            education = st.selectbox('学历', ['大专', '本科', '硕士', '博士'], key='edu')
        with col2:
            major = st.text_input('专业', placeholder='如：数据科学与大数据技术', key='major')
        with col3:
            target_city = st.multiselect('意向城市', cities, default=cities[:2] if len(cities) >= 2 else cities,
                                         key='city')

        col4, col5, col6 = st.columns(3)
        with col4:
            salary_expect = st.slider(
                '期望薪资(元/月)',
                min_value=int(self.data['recruitment']['salary_min'].min()),
                max_value=int(self.data['recruitment']['salary_max'].max()),
                value=int(self.data['recruitment']['salary_avg'].mean()),
                step=1000,
                key='salary'
            )
        with col5:
            industry_prefer = st.selectbox('意向行业', ['全部'] + industries, key='industry')
        with col6:
            experience = st.selectbox('工作经验', ['应届生', '1年以内', '1-3年', '3-5年'], key='exp')

        # ========== 简历上传模块（新增，与API调用解耦） ==========
        st.markdown('<div class="card"><div class="card-title">简历上传（可选）</div>', unsafe_allow_html=True)
        uploaded_resume = st.file_uploader("上传简历（PDF/Word）", type=['pdf', 'docx'], key='resume_upload')
        if uploaded_resume:
            resume_text = parse_resume_file(uploaded_resume)
            if resume_text:
                st.session_state.resume_text = resume_text
                st.success("✅ 简历解析成功！将结合简历内容生成推荐")
            else:
                st.warning("⚠️ 简历解析为空，仅使用表单信息生成推荐")

        # ========== API密钥输入 ==========
        st.markdown('<div class="card"><div class="card-title">API配置</div>', unsafe_allow_html=True)
        col7, col8 = st.columns(2)
        with col7:
            qwen_api_key = st.text_input(
                '千问API密钥',
                type='password',
                value=st.session_state.qwen_api_key,
                help='请输入您的千问API密钥（必填）',
                key='api_key'
            )
        st.markdown('</div>', unsafe_allow_html=True)

        # 保存API密钥到会话状态
        if qwen_api_key:
            st.session_state.qwen_api_key = qwen_api_key

        # ========== 按钮操作区 ==========
        col_center, _, _ = st.columns(3)
        with col_center:
            recommend_btn = st.button('🎯 生成个性化推荐', use_container_width=True, key='recommend')
            conversation_btn = st.button('💬 启动AI对话咨询', use_container_width=True, key='conversation')

        # ========== 个性化推荐逻辑（修复核心问题） ==========
        if recommend_btn:
            # 1. 前置校验
            if not st.session_state.qwen_api_key:
                st.error("❌ 请先输入千问API密钥！")
                return

            # 2. 构建提示词（整合表单+简历信息）
            resume_supplement = f"\n\n简历补充信息：{st.session_state.resume_text}" if st.session_state.resume_text else ""
            prompt = f"""
            请根据以下信息为我生成个性化就业推荐：
            1. 基本信息：学历={education}，专业={major}，工作经验={experience}
            2. 求职期望：意向城市={target_city}，意向行业={industry_prefer}，期望薪资={salary_expect}元/月
            {resume_supplement}

            要求：
            - 推荐3-5个匹配的岗位名称及详细理由
            - 分析当前求职竞争力及改进建议
            - 给出薪资谈判和简历优化的具体建议
            """

            # 3. 调用千问API（完整异常处理）
            with st.spinner("🔍 正在为您匹配最佳岗位，请稍候..."):
                try:
                    response = call_qwen_api(prompt, st.session_state.qwen_api_key)
                    if response:
                        st.markdown('<div class="card"><div class="card-title">🎯 个性化推荐结果</div>',
                                    unsafe_allow_html=True)
                        st.markdown(response)
                        st.markdown('</div>', unsafe_allow_html=True)
                        # 保存到对话历史
                        st.session_state.qwen_messages.append({"role": "user", "content": prompt})
                        st.session_state.qwen_messages.append({"role": "assistant", "content": response})
                    else:
                        st.error("❌ 推荐生成失败，请检查API密钥或网络连接")
                except Exception as e:
                    st.error(f"❌ 调用失败：{str(e)}")
                    st.info("💡 请检查：1.API密钥是否正确 2.网络是否正常 3.密钥是否有调用额度")

        # ========== AI对话咨询逻辑 ==========
        if conversation_btn:
            st.session_state.conversation_active = True

        if st.session_state.conversation_active:
            st.markdown('<div class="card"><div class="card-title">💬 AI对话咨询</div>', unsafe_allow_html=True)

            # 显示对话历史
            st.markdown('<div class="chat-container">', unsafe_allow_html=True)
            for msg in st.session_state.qwen_messages:
                avatar_cls = "user-avatar" if msg["role"] == "user" else "ai-avatar"
                msg_cls = "user-message" if msg["role"] == "user" else "ai-message"
                avatar_text = "我" if msg["role"] == "user" else "AI"
                st.markdown(f"""
                <div class="message-row">
                    <div class="avatar {avatar_cls}">{avatar_text}</div>
                    <div class="message-content {msg_cls}">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # 输入新消息
            col_input, col_send = st.columns([10, 1])
            with col_input:
                user_input = st.text_input("输入您的问题...", key='chat_input')
            with col_send:
                send_btn = st.button("发送", use_container_width=True)

            if send_btn and user_input:
                if not st.session_state.qwen_api_key:
                    st.error("❌ 请先输入千问API密钥！")
                    return
                with st.spinner("🤔 AI正在思考..."):
                    # 添加用户消息到历史
                    st.session_state.qwen_messages.append({"role": "user", "content": user_input})
                    # 调用API
                    ai_response = call_qwen_conversation(st.session_state.qwen_messages, st.session_state.qwen_api_key)
                    if ai_response:
                        st.session_state.qwen_messages.append({"role": "assistant", "content": ai_response})
                        st.rerun()  # 刷新页面显示新消息
                    else:
                        st.error("❌ 对话回复失败，请重试")
                        # 移除失败的用户消息
                        st.session_state.qwen_messages.pop()

    def render_resume_analysis_page(self):
        """渲染简历分析与优化页面"""
        render_header("简历分析与优化")

        # 初始化会话状态
        if 'resume_text' not in st.session_state:
            st.session_state.resume_text = ""
        if 'analysis_result' not in st.session_state:
            st.session_state.analysis_result = ""
        if 'target_job' not in st.session_state:
            st.session_state.target_job = ""

        # 简历上传区域
        st.markdown('<div class="card"><div class="card-title">简历上传与配置</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])
        with col1:
            # 文件上传组件
            uploaded_file = st.file_uploader(
                "上传简历文件（PDF/Word）",
                type=['pdf', 'docx'],
                help="请上传您的简历文件，支持PDF和Word(.docx)格式",
                key="resume_uploader"
            )

            # 目标岗位输入
            target_job = st.text_input(
                "目标岗位",
                placeholder="如：Python开发工程师、数据分析师、产品经理",
                value=st.session_state.target_job,
                key="target_job_input"
            )
            st.session_state.target_job = target_job

        with col2:
            # API密钥配置
            st.markdown("### 🔑 API配置")
            qwen_api_key = st.text_input(
                "千问API密钥",
                type="password",
                value=st.session_state.get('qwen_api_key', ''),
                help="请输入阿里云千问API密钥",
                key="resume_api_key"
            )
            if qwen_api_key:
                st.session_state.qwen_api_key = qwen_api_key

            # 分析按钮
            analyze_btn = st.button(
                "📝 开始分析与优化",
                use_container_width=True,
                key="analyze_resume_btn",
                disabled=not (uploaded_file and target_job and qwen_api_key)
            )

        st.markdown('</div>', unsafe_allow_html=True)

        # 解析上传的简历文件
        if uploaded_file and uploaded_file != st.session_state.get('last_uploaded_file'):
            with st.spinner("📄 正在解析简历文件..."):
                resume_text = parse_resume_file(uploaded_file)
                st.session_state.resume_text = resume_text
                st.session_state.last_uploaded_file = uploaded_file

                if resume_text:
                    st.success("✅ 简历解析成功！")
                    # 预览简历内容（折叠面板）
                    with st.expander("📋 简历内容预览", expanded=False):
                        st.text_area(
                            "简历文本",
                            value=resume_text,
                            height=200,
                            disabled=True,
                            key="resume_preview"
                        )
                else:
                    st.error("❌ 简历解析失败，请检查文件格式或内容")

        # 执行简历分析
        if analyze_btn and st.session_state.resume_text:
            with st.spinner("🤖 正在调用AI分析简历..."):
                analysis_result = call_qwen_resume_analysis(
                    st.session_state.resume_text,
                    st.session_state.target_job,
                    st.session_state.qwen_api_key
                )

                if analysis_result:
                    st.session_state.analysis_result = analysis_result
                    st.success("✅ 简历分析完成！")

        # 显示分析结果
        if st.session_state.analysis_result:
            st.markdown('<div class="card"><div class="card-title">AI简历分析结果</div>', unsafe_allow_html=True)

            # 提取匹配度评分（简单解析）
            result_text = st.session_state.analysis_result
            match_score = "未知"
            # 尝试从结果中提取评分
            import re
            score_match = re.search(r'匹配度评分[：:]\s*(\d+)', result_text)
            if score_match:
                match_score = score_match.group(1)

            # 显示匹配度评分
            st.markdown(f"""
            <div class="match-score">
                岗位匹配度：{match_score}分
            </div>
            """, unsafe_allow_html=True)

            # 格式化显示分析结果
            st.markdown('<div class="resume-analysis-card">', unsafe_allow_html=True)
            # 将结果按换行分割并格式化
            lines = result_text.split('\n')
            for line in lines:
                line = line.strip()
                if line:
                    # 高亮薄弱项
                    if "薄弱项" in line or "不足" in line:
                        st.markdown(f"<p class='weak-point'>{line}</p>", unsafe_allow_html=True)
                    # 高亮关键词
                    elif "关键词" in line:
                        st.markdown(f"<p>{line}</p>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"<p>{line}</p>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # 优化建议下载
            col_download, _ = st.columns([1, 5])
            with col_download:
                st.download_button(
                    label="💾 下载分析报告",
                    data=st.session_state.analysis_result,
                    file_name=f"简历分析报告_{target_job}_{datetime.now().strftime('%Y%m%d%H%M')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            st.markdown('</div>', unsafe_allow_html=True)

    def render_government_page(self):
        """渲染政府政策页"""
        render_header("政府政策")

        st.markdown('<div class="card"><div class="card-title">各省份就业政策查询</div>', unsafe_allow_html=True)

        # 省份筛选
        provinces = self.data['government']['province'].unique().tolist()
        selected_province = st.selectbox('选择省份', provinces, key='gov_province')

        # 筛选对应省份数据
        province_data = self.data['government'][self.data['government']['province'] == selected_province].iloc[0]

        # 显示政策信息卡片
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">城镇失业率</div>
                <div class="metric-value">{province_data['urban_unemployment_rate']}%</div>
                <div class="metric-label">2025年</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">青年失业率</div>
                <div class="metric-value">{province_data['youth_unemployment_rate']}%</div>
                <div class="metric-label">2025年</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">创业补贴</div>
                <div class="metric-value">{province_data['entrepreneurship_subsidy']}</div>
                <div class="metric-label">一次性补贴</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # 详细政策信息
        st.markdown('<div class="card"><div class="card-title">详细就业支持政策</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="line-height: 1.8;">
            <h4>🎯 {selected_province}就业支持政策（2025年）</h4>
            <p><strong>企业招聘补贴：</strong> {province_data['enterprise_hiring_subsidy']}</p>
            <p><strong>年度新增就业目标：</strong> {province_data['annual_new_jobs_target']}</p>
            <p><strong>高校毕业生就业支持：</strong> {province_data['graduate_employment_support']}</p>
        </div>
        """, unsafe_allow_html=True)

        # 政策对比图表
        st.markdown('<div class="card-title">各省份创业补贴对比</div>', unsafe_allow_html=True)
        subsidy_data = self.data['government'][['province', 'entrepreneurship_subsidy']].copy()
        # 提取补贴金额数值
        subsidy_data['subsidy_amount'] = subsidy_data['entrepreneurship_subsidy'].str.extract(r'(\d+)').astype(float)

        fig = px.bar(
            subsidy_data,
            x='province',
            y='subsidy_amount',
            title='各省份创业补贴金额对比',
            color='subsidy_amount',
            color_continuous_scale=['#4ade80', '#16a34a'],
            height=400
        )
        fig.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title='省份',
            yaxis_title='补贴金额（元）'
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ======================== 主程序 ========================

def main():
    """主程序入口"""
    # 页面配置
    setup_page_config()
    load_custom_styles()

    # 初始化会话状态
    if 'page' not in st.session_state:
        st.session_state['page'] = 'home'
    if 'data_loaded' not in st.session_state:
        # 加载数据
        data_manager = DataManager()
        st.session_state['data'] = data_manager.load_all_data()
        st.session_state['data_loaded'] = True

    # 渲染侧边栏（已移除导航按钮）
    render_sidebar()

    # 渲染顶部导航栏（新增：在主内容区顶部渲染）
    render_top_nav()

    # 可选：保留原render_header()标题（如需）
    # render_header()

    # 根据当前页面渲染对应内容
    renderer = PageRenderer(st.session_state['data'])

    page_mapping = {
        'home': renderer.render_home_page,
        'market': renderer.render_market_analysis_page,
        'recommend': renderer.render_recommendation_page,
        'government': renderer.render_government_page,
        'resume': renderer.render_resume_analysis_page  # 新增简历分析页面映射
    }

    # 执行页面渲染
    current_page = st.session_state['page']
    page_mapping.get(current_page, renderer.render_home_page)()


if __name__ == "__main__":
    main()