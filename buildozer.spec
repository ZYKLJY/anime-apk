[app]
title = 动漫线稿填充绘制器
package.name = animedrawer
package.domain = org.user

source.dir = .
source.include_exts = py,png,jpg,jpeg,webp

version = 1.0.0

requirements = python3,kivy,numpy,opencv,pillow,requests,plyer,android

orientation = portrait
fullscreen = 0

android.permissions = INTERNET,ACCESS_NETWORK_STATE,READ_EXTERNAL_STORAGE,WRITE_EXTERNAL_STORAGE,READ_MEDIA_IMAGES
android.api = 33
android.minapi = 24
android.archs = arm64-v8a,armeabi-v7a

android.allow_backup = True

[buildozer]
log_level = 2
warn_on_root = 1