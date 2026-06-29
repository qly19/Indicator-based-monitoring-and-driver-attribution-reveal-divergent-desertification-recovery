"""
GEE认证 - 生成URL，手动粘贴授权码
适配 earthengine-api 1.x
"""
import ee.oauth
import hashlib
import base64
import secrets
import json
from pathlib import Path

# 生成 PKCE code verifier/challenge
code_verifier = secrets.token_urlsafe(32)
code_challenge = base64.urlsafe_b64encode(
    hashlib.sha256(code_verifier.encode()).digest()
).decode().rstrip('=')

# 生成认证URL
auth_url = ee.oauth.get_authorization_url(code_challenge)

print("=" * 60)
print("请在浏览器中打开以下链接:")
print()
print(auth_url)
print()
print("登录Google账号后，复制授权码粘贴到下方:")
print("=" * 60)

auth_code = input("授权码: ").strip()

# 用授权码换取token
ee.oauth.request_token(auth_code, code_verifier)

# 测试
import ee
ee.Initialize(project='earthengine-legacy')
point = ee.Geometry.Point(109.5, 38.5)
elev = ee.Image('USGS/SRTMGL1_003').sample(point, 500).first().get('elevation').getInfo()
print(f"\nGEE 认证成功! 毛乌素中心高程 = {elev} m")
print("认证信息已保存，后续无需重复认证。")
