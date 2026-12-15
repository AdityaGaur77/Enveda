import sys
for m in ("pandas","pyarrow","numpy","scipy"):
    try:
        x=__import__(m); print(m, getattr(x,"__version__","?"))
    except Exception as e:
        print(m,"ERR",repr(e))
