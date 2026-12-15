import argparse
import calendar
import os
from datetime import date, datetime, timedelta
from typing import Hashable, Any

import akshare as ak
import pandas as pd
import mplfinance as mpf
import matplotlib.pyplot as plt
from lunardate import LunarDate
import baostock as bs
from pandas import DataFrame
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages


# 设置 Matplotlib 中文字体
font_path = "/System/Library/Fonts/Hiragino Sans GB.ttc"

if os.path.exists(font_path):
    font_manager.fontManager.addfont(font_path)
    font_name = font_manager.FontProperties(fname=font_path).get_name()

    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False

    print(f"Matplotlib 使用字体：{font_name}")
else:
    raise FileNotFoundError(f"找不到中文字体：{font_path}")

# 设置 AKShare 全局请求超时
ak.set_timeout((20, 120))


def get_spring_festival_date(year: int) -> date:
    """
    获取指定公历年份春节（农历正月初一）的公历日期。
    """
    return LunarDate(year, 1, 1).to_solar_date()


def shift_months(d: date, months: int) -> date:
    """
    日期向前或向后移动指定月份。
    如果目标月份不存在对应日期，则取该月最后一天。
    """
    total_month = d.year * 12 + d.month - 1 + months
    year, month_index = divmod(total_month, 12)
    month = month_index + 1

    day = min(d.day, calendar.monthrange(year, month)[1])

    return date(year, month, day)


def get_target_date(year: int, month: int, day: int) -> date:
    """
    根据年份生成目标日期。
    例如 2月29日遇到非闰年时，使用2月28日。
    """
    actual_day = min(day, calendar.monthrange(year, month)[1])
    return date(year, month, actual_day)


def fetch_akshare_data(
    stock_code: str,
    start_date: date,
    end_date: date
) -> pd.DataFrame:
    print(f"[akshare] 正在获取股票 {stock_code} 的历史行情...")

    df = ak.stock_zh_a_hist_em(
        symbol=stock_code,
        period="daily",
        start_date=start_date.strftime("%Y%m%d"),
        end_date=end_date.strftime("%Y%m%d"),
        adjust="qfq"
    )

    if df is None or df.empty:
        raise ValueError("没有获取到股票历史行情数据，请检查股票代码或数据源。")

    df["日期"] = pd.to_datetime(df["日期"])
    df = df.rename(columns={
        "日期": "Date", "开盘": "Open", "收盘": "Close",
        "最高": "High", "最低": "Low", "成交量": "Volume"
    })

    columns = ["Open", "High", "Low", "Close", "Volume"]
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=columns)
    df = df.set_index("Date").sort_index()

    # 获取股票名称
    stock_name = stock_code

    try:
        stock_info = ak.stock_info_a_code_name()

        name_row = stock_info.loc[
            stock_info["code"] == stock_code,
            "name"
        ]

        if not name_row.empty:
            stock_name = str(name_row.iloc[0])

    except Exception as e:
        print(f"[akshare] 获取股票名称失败：{e}")

    print(f"[akshare] 股票名称：{stock_name}")

    return df, stock_name



def fetch_baostock_data(
    stock_code: str,
    start_date: date,
    end_date: date
) -> tuple[DataFrame, str | Any]:
    if bs is None:
        raise ImportError("未安装 baostock，请先 pip install baostock")

    print(f"[baostock] 正在获取股票 {stock_code} 的历史行情...")

    # baostock 需要交易所前缀
    if stock_code.startswith(("6", "9")):
        bs_code = f"sh.{stock_code}"
    else:
        bs_code = f"sz.{stock_code}"

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock 登录失败: {lg.error_msg}")

    # 默认使用股票代码作为名称，查询失败时兜底
    stock_name = stock_code

    try:
        # 1. 获取股票历史行情
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume",
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
            frequency="d",
            adjustflag="2"
        )
        if rs.error_code != "0":
            raise RuntimeError(f"baostock 查询失败: {rs.error_msg}")

        rows = []
        while rs.next():
            rows.append(rs.get_row_data())

        df = pd.DataFrame(rows, columns=rs.fields)

        # 2. 获取股票名称（注意：必须在 logout 之前）
        rs_info = bs.query_stock_basic(code=bs_code)

        if rs_info.error_code == "0" and rs_info.next():
            stock_info = rs_info.get_row_data()
            stock_name = stock_info[1]

        print(f"[baostock] 股票名称：{stock_name}")

    finally:
        # 3. 所有查询完成后再退出登录
        bs.logout()

    if df.empty:
        raise ValueError("没有获取到股票历史行情数据，请检查股票代码或数据源。")

    df["date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={
        "date": "Date", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume"
    })

    columns = ["Open", "High", "Low", "Close", "Volume"]
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=columns)

    # 注意：akshare 成交量单位是“手”，baostock 是“股”，除以100对齐
    df["Volume"] = df["Volume"] / 100

    df = df.set_index("Date").sort_index()

    return df, stock_name


def fetch_stock_data(
    stock_code: str,
    start_date: date,
    end_date: date,
    mode: str = "baostock"
) -> tuple[Hashable, Hashable] | tuple[DataFrame, str | Any]:
    if mode == "akshare":
        df, stock_name = fetch_akshare_data(
            stock_code, start_date, end_date
        )
        return df, stock_name
    elif mode == "baostock":
        df, stock_name = fetch_baostock_data(
            stock_code, start_date, end_date
        )
        return df, stock_name
    else:
        raise ValueError(f"不支持的数据源: {mode}")


def draw_kline(
    stock_data: pd.DataFrame,
    stock_code: str,
    stock_name: str,
    year: int,
    target_date: date,
    pdf_pages: PdfPages
):
    """
    绘制指定年份的日K线图，并写入PDF。
    """

    # 计算目标日期前后两个月
    start_date = shift_months(target_date, -2)
    end_date = shift_months(target_date, 2)

    # 当前日期不能超过今天
    end_date = min(end_date, date.today())

    # 筛选行情数据
    df = stock_data.loc[
        (stock_data.index >= pd.Timestamp(start_date)) &
        (stock_data.index <= pd.Timestamp(end_date))
    ].copy()

    if df.empty:
        # 没有行情数据时，也生成一页提示
        fig, ax = plt.subplots(figsize=(14, 8))

        ax.text(
            0.5, 0.5,
            f"No trading data: {year}",
            ha="center",
            va="center",
            fontsize=18
        )

        ax.set_axis_off()

        pdf_pages.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        print(f"[警告] {year} 年没有交易数据")
        return

    style = mpf.make_mpf_style(
        base_mpf_style="yahoo",
        rc={
            "font.family": font_name,
            "axes.unicode_minus": False
        }
    )

    # 绘制K线图
    fig, axlist = mpf.plot(
        df,
        type="candle",
        style=style,
        volume=True,
        figsize=(14, 8),
        title=(
            f"{stock_name} ({stock_code}) | {year} "
            f"| {start_date} ~ {end_date}"
        ),
        ylabel="Price",
        ylabel_lower="Volume",
        datetime_format="%m-%d",
        xrotation=30,
        vlines={
            "vlines": [pd.Timestamp(target_date)],
            "colors": "blue",
            "linestyle": "--",
            "linewidths": 1.2
        },
        returnfig=True
    )

    # 将当前年份的图写入PDF
    pdf_pages.savefig(fig, bbox_inches="tight")

    # 关闭当前图，释放内存
    plt.close(fig)

    print(f"[完成] 已将 {year} 年K线图写入PDF")



def main():

    parser = argparse.ArgumentParser(
        description="生成近10年指定日期或春节前后两个月的股票日K线图"
    )

    parser.add_argument(
        "--date",
        required=True,
        help="指定日期，格式 MM-DD；00-00 表示春节"
    )

    parser.add_argument(
        "--code",
        required=True,
        help="股票代码，例如 000001"
    )

    parser.add_argument(
        "--mode",
        choices=["akshare", "baostock"],
        default="baostock",
        help="数据源，默认 baostock"
    )

    args = parser.parse_args()

    stock_code = args.code.strip()
    date_str = args.date.strip()
    mode = args.mode

    if not stock_code.isdigit() or len(stock_code) != 6:
        raise ValueError("股票代码必须是6位数字")

    # 最近10个自然年度，包含当前年份
    current_year = date.today().year
    years = list(range(current_year - 9, current_year + 1))

    # 判断是否为春节模式
    is_spring_festival = (date_str == "00-00")

    if is_spring_festival:
        print("当前模式：春节模式")

        # 逐年计算春节的公历日期
        target_dates = {}

        for year in years:
            spring_date = get_spring_festival_date(year)
            target_dates[year] = spring_date

            print(f"{year}年春节：{spring_date}")

        output_suffix = "spring_festival"

    else:
        # 普通指定日期模式
        try:
            month, day = map(int, date_str.split("-"))

            if not 1 <= month <= 12:
                raise ValueError("月份必须在1~12之间")

            if not 1 <= day <= calendar.monthrange(2024, month)[1]:
                raise ValueError("日期不合法")

        except ValueError as e:
            raise ValueError(
                "日期格式错误，请使用 MM-DD，例如 06-15，"
                "或者使用 00-00 表示春节"
            ) from e

        print(f"当前模式：指定日期模式，日期 {date_str}")

        target_dates = {
            year: get_target_date(year, month, day)
            for year in years
        }

        output_suffix = date_str.replace("-", "")

    # 计算整个10年的数据获取范围
    first_target = target_dates[years[0]]
    last_target = target_dates[years[-1]]

    start_date = shift_months(first_target, -2)

    end_date = min(
        shift_months(last_target, 2),
        date.today()
    )

    print(f"\n数据获取范围：{start_date} ~ {end_date}")

    # 创建输出目录
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    # PDF 文件名沿用原来的目录名称
    pdf_name = f"{stock_code}_{output_suffix}_{mode}.pdf"
    pdf_path = os.path.join(output_dir, pdf_name)

    # 一次性获取10年的历史行情
    stock_data, stock_name = fetch_stock_data(
        stock_code,
        start_date,
        end_date,
        mode=mode
    )

    # 将10年的K线图写入同一个PDF
    with PdfPages(pdf_path) as pdf_pages:

        for year in years:

            target_date = target_dates[year]

            print(
                f"\n正在生成 {year} 年K线图，"
                f"中心日期：{target_date}"
            )

            draw_kline(
                stock_data,
                stock_code,
                stock_name,
                year,
                target_date,
                pdf_pages
            )

    print("\n================================")
    print("10年K线图PDF生成完毕！")
    print(f"PDF文件路径：{pdf_path}")
    print("================================")


if __name__ == "__main__":
    main()