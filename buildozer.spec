[app]
title = 动漫线稿填充绘制器
package.name = animedrawer
package.domain = org.user

source.dir = .
source.include_exts = py,png,jpg,jpeg,webp

version = 1.0.0

# 关键：使用 p4a 的 opencv recipe，并锁定稳定的 numpy 版本
requirements = python3,kivy,numpy==1.26.5,pillow,requests,certifi,urllib3,charset-normalizer,idna,opencv,android

orientation = portrait
fullscreen = 0

android.permissions = INTERNET,ACCESS_NETWORK_STATE,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,READ_MEDIA_IMAGES

# 关键：使用稳定的 NDK 版本
android.ndk = 25b
android.api = 34
android.minapi = 24
android.build_tools_version = 34.0.0
android.accept_sdk_license = True
android.skip_update = True

android.archs = arm64-v8a
android.allow_backup = True

p4a.bootstrap = sdl2
# 关键：限制并行编译任务数，防止内存不足
p4a.extra_args = --jobs=2

[buildozer]
log_level = 2
warn_on_root = 1
