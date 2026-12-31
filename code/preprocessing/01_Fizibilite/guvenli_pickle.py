"""D3 (Mendeley LFP) .pkl dosyaları için beyaz listeli yükleyici.

pickle yüklenirken kod çalıştırabilir. Bu yükleyici yalnız 02_Veri/indirme_kaydi.md'de
statik taramayla bulunan pandas/numpy globallerine izin verir; başka her global hata verir.
pd.read_pickle ya da pickle.load doğrudan KULLANILMAZ.
"""
import io
import pickle
import zipfile

IZINLI = {
    ("builtins", "slice"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
}


class _Kisitli(pickle.Unpickler):
    def find_class(self, module, name):
        # numpy 2.x eski "numpy.core" yolunu "numpy._core"a yönlendirir.
        if (module, name) not in IZINLI:
            raise pickle.UnpicklingError(f"izinsiz global: {module}.{name}")
        if module.startswith("numpy.core"):
            module = module.replace("numpy.core", "numpy._core", 1)
        return super().find_class(module, name)


def yukle_zipten(zip_yolu, ad):
    with zipfile.ZipFile(zip_yolu) as z:
        return _Kisitli(io.BytesIO(z.read(ad))).load()
