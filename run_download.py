"""一键下载全部 MODIS 数据"""
import os
import sys

# 强制 stdout 不缓冲
sys.stdout.reconfigure(line_buffering=True)

os.environ['EARTHDATA_USERNAME'] = 'lizeqin'
os.environ['EARTHDATA_PASSWORD'] = 'LZQ512512aa!'

from download_modis import download_all

# 下载全部数据: 两个研究区 × 四种产品 × 2000-2023年
download_all()
