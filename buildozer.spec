[app]
title = 动漫线稿填充绘制器
package.name = animedrawer
package.domain = org.user

source.dir = .
source.include_exts = py,png,jpg,jpeg,webp

version = 1.0.0

requirements = python3,kivy,numpy,pillow,requests,certifi,urllib3,charset-normalizer,idna,opencv,android

orientation = portrait
fullscreen = 0

android.permissions = INTERNET,ACCESS_NETWORK_STATE,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,READ_MEDIA_IMAGES,MANAGE_EXTERNAL_STORAGE

# 关键：强制使用 GitHub 运行器自带 SDK，并锁定稳定版本
android.sdk_path = /usr/local/lib/android/sdk
android.ndk = 25b
android.ndk_path = /usr/local/lib/android/sdk/ndk/25.2.9519653

android.api = 34
android.minapi = 24
android.build_tools_version = 34.0.0
android.accept_sdk_license = True

android.archs = arm64-v8a
android.allow_backup = True

p4a.bootstrap = sdl2

[buildozer]
log_level = 2
warn_on_root = 1
