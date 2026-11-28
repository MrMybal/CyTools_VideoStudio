from pathlib import Path
import gsplat
path=Path(gsplat.__file__).parent/'cuda/_backend.py'
source=path.read_text(encoding='utf-8-sig')
source=source.replace('extra_cflags = [opt_level, "-Wno-attributes"]','extra_cflags = ["/O2"] if os.name == "nt" else [opt_level, "-Wno-attributes"]')
path.write_text(source,encoding='utf-8')
