"""Custom presets saved by Video Script Lab.

The values are executable Video Script Lab filter scripts. This file is read
when the app opens and is safe to edit while the app is closed.
"""

APP_PRESETS = {
    'DVD interlaced': "clip = src_clip\n\nclip = clip.resize((360, 240), Image.BICUBIC)\n\nclip = mpeg2_compress(clip, qscale=8, gop=15, bframes=2, motion_est='epzs', bitrate_bpp=0.4, me_range=0, mv_penalty=1.0, interlaced=True)\n\nout_clip = clip\n",
    'Heavy MPEG-2 (no motion search)': "clip = src_clip\n\nclip = clip.resize((360, 240), Image.BILINEAR)\n\n#starved encoder, motion search off\nclip = mpeg2_compress(clip, qscale=22, gop=15, bframes=2, motion_est='zero', bitrate_bpp=0.12)\n\nout_clip = clip\n",
    'Micro shimmer demo': 'clip = src_clip\n\nclip = micro_shimmer(clip, amplitude=0.5, detail_sigma=1.2, gain_jitter=0.2, field_scale=24.0, persistence=0.0, luma_only=True, seed=0)\n\nout_clip = clip\n',
    'SD tape + MPEG-2': "clip = src_clip\n\nclip = clip.filter(ImageFilter.GaussianBlur(radius=0.6))\n\nclip = clip.resize((360, 240), Image.BICUBIC)\n\nclip = micro_shimmer(clip, amplitude=0.3, detail_sigma=1.2, gain_jitter=0.1, field_scale=24.0, persistence=0.3, luma_only=True, seed=0)\n\n#chroma bleed\nclip = degrade_chroma(clip, blur_radius=2.0, axis='h', shift=1)\n\nclip = mpeg2_compress(clip, qscale=10, gop=12, bframes=2, motion_est='epzs')\n\nout_clip = clip\n",
    'Starved MPEG-2 ghosting': "clip = src_clip\n\nclip = clip.resize((360, 240), Image.BILINEAR)\n\n#bitrate cap + lazy, short-range motion search: ghost trails and stuck grain until the next I-frame\nclip = mpeg2_compress(clip, qscale=8, gop=30, bframes=0, motion_est='epzs', bitrate_bpp=0.1, me_range=4, mv_penalty=8.0, interlaced=False)\n\nout_clip = clip\n",
}
