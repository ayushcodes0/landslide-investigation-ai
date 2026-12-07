from types import SimpleNamespace as NS

from core.photo_check import check_photo, person_fraction


def _seg(*dets, w=1000, h=1000):
    return NS(image_width=w, image_height=h,
              detections=[NS(class_name=c, confidence=f) for c, f in dets])


def _person(x1, y1, x2, y2):
    return NS(class_name="person", bbox=(x1, y1, x2, y2))


def test_no_detections_rejected():
    assert not check_photo(_seg(), []).ok


def test_portrait_rejected():
    v = check_photo(_seg(("landslide debris", 0.4)), [_person(100, 100, 900, 900)])
    assert not v.ok and "people" in v.title


def test_landslide_accepted():
    assert check_photo(_seg(("landslide scar", 0.8), ("landslide debris", 0.6)), []).ok


def test_scar_overrides_people():
    assert check_photo(_seg(("landslide scar", 0.7)), [_person(0, 0, 500, 500)]).ok


def test_small_person_ignored():
    assert check_photo(_seg(("landslide debris", 0.5)), [_person(0, 0, 100, 100)]).ok


def test_person_fraction_sums():
    assert abs(person_fraction([_person(0, 0, 100, 100)] * 3, 100, 100) - 1.0) < 1e-9
