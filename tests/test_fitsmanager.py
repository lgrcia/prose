from astropy.io.fits import Header

from prose import FitsManager, Image, Telescope


def test_empty_header(tmp_path):
    im = Image()
    im.writeto(tmp_path / "test.fits")

    FitsManager(tmp_path)


def test_custom_fm(tmp_path):
    im = Image()

    keyword = "FILT"
    value = "test_filter"

    im.header[keyword] = value
    im.writeto(tmp_path / "test.fits")

    telescope = Telescope(keyword_filter=keyword)

    fm = FitsManager(tmp_path, telescope=telescope)
    assert fm.observations().iloc[0]["filter"] == value


def test_path_with_single_quote(tmp_path):
    quoted_dir = tmp_path / "O'Brien"
    quoted_dir.mkdir()
    fits_path = quoted_dir / "test.fits"
    Image().writeto(fits_path)

    fm = FitsManager(quoted_dir)
    listed = fm.files(path=True).path.values
    assert len(listed) == 1
    assert "'" in listed[0]
    assert fm._path_in(listed[0])

    fm.scan_files(list(listed))
    assert len(fm.files(path=True)) == 1
