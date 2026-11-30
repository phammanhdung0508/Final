from backend.photo_gallery import gallery_photos


def test_gallery_keeps_main_first_and_skips_duplicates_swatches_and_other_hosts():
    base = 'https://m.media-amazon.com/images/I/'
    main = base + 'main._AC_.jpg'
    side = base + 'side._AC_.jpg'
    thumb = base + 'side._AC_US40_.jpg'
    images = [
        {'variant': 'PT01', 'large': side, 'thumb': thumb},
        {'variant': 'SWCH', 'large': base + 'swatch.jpg'},
        {'variant': 'PT02', 'large': base + 'main._AC_SL1500_.jpg'},
        {'variant': 'MAIN', 'large': main},
        {'variant': 'BACK', 'large': 'https://example.org/back.jpg'},
    ]
    assert gallery_photos(images) == [{'src': main, 'thumb': main}, {'src': side, 'thumb': thumb}]
