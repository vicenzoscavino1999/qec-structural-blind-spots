"""Build only the G3 BP+LSD extension. Leave the installed ldpc wheel untouched."""
import argparse, base64, hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
from urllib.request import Request, urlopen
import numpy

ARCHIVE_HASH = '729376026af4e46e550c333152f073dcf42224589380d309f38923e00736ceba'
HEADERS = {'robin_growth_policy.h':'eba8cdfa07eb7a85ff7777b5da0f3e0f5861ec45',
           'rng.hpp':'059046dc4b6d2b0158dcff739d741a520e1c2088',
           'osd_dense.hpp':'77a883efd0b9007a7fa7551837a71366c964d586',
           'sort.hpp':'e1c68393f0424e7e6b00b6512a0c2ae193d50843',
           'sparse_matrix_util.hpp':'990d7b16512d9befc0643aa5f723d917eade6766',
           'util.hpp':'849131f01e18fa2ff6cfe11a8680e133951cdb8c',
           'robin_hash.h':'5fdc07f958061840820a8d6827e0b41d72c5d2df',
           'robin_map.h':'aeb354c3c0201283ac719327ce74d1392f867f11',
           'robin_set.h':'54789509c500b7efd78cfa2645889afa3a2cc06d'}

def get(url):
    return urlopen(Request(url,headers={'User-Agent':'G3-calibration'}),timeout=30).read()

def build(out, sdist):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        if not sdist:
            files=json.loads(get('https://pypi.org/pypi/ldpc/2.4.1/json'))['urls']
            sdist=root/'source.tar.gz'
            sdist.write_bytes(get(next(f['url'] for f in files if f['packagetype']=='sdist')))
        assert hashlib.sha256(sdist.read_bytes()).hexdigest()==ARCHIVE_HASH
        with tarfile.open(sdist) as archive:
            archive.extractall(root,filter='data')
        src=root/'ldpc-2.4.1'
        hdr=src/'src_cpp'/'lsd.hpp'
        original=hdr.read_text(encoding='utf-8')
        needle='for (auto cl: merge_list) {'
        assert original.count(needle)==1
        stable='''std::vector<LsdCluster*> ordered(merge_list.begin(), merge_list.end());
            std::sort(ordered.begin(), ordered.end(), [](const auto* a, const auto* b) {
                return a->cluster_id < b->cluster_id;
            });
            for (auto cl: ordered) {'''
        hdr.write_text(original.replace(needle,stable),encoding='utf-8')
        for name,sha in HEADERS.items():
            data=base64.b64decode(json.loads(get('https://api.github.com/repos/quantumgizmos/ldpc/git/blobs/'+sha))['content'])
            assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==sha
            (root/name).write_bytes(data)
        if sys.platform != "win32":
            import sysconfig
            compiler = os.environ.get("CXX") or shutil.which("c++")
            if not compiler:
                raise RuntimeError("Install a C++20 compiler or set CXX.")
            target=out/"_bplsd_decoder.so"
            cmd=[compiler,"-shared","-fPIC","-O3","-std=c++20","-I"+sysconfig.get_path("include"),
                 "-I"+numpy.get_include(),"-I"+str(root),"-I"+str(src/"src_cpp"),
                 str(src/"src_python/ldpc/bplsd_decoder/_bplsd_decoder.cpp"),"-o",str(target)]
            if sys.platform == "darwin":cmd.extend(["-undefined","dynamic_lookup"])
            subprocess.run(cmd,cwd=root,check=True)
            return target
        vswhere=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio'/'Installer'/'vswhere.exe'
        vs=subprocess.check_output([str(vswhere),'-latest','-products','*','-requires',
                                    'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                    '-property','installationPath'],text=True).strip()
        bat=Path(vs)/'VC/Auxiliary/Build/vcvars64.bat'
        lines=subprocess.check_output(f'cmd.exe /d /u /c call "{bat}" >nul && set',encoding='utf-16-le').splitlines()
        env=dict(os.environ)
        for line in lines:
            if '=' in line and not line.startswith('='):
                k,v=line.split('=',1)
                env[k.upper()]=v
        pyd=out/'_bplsd_decoder.pyd'
        cmd=[shutil.which('cl.exe',path=env['PATH']),'/nologo','/LD','/MD','/EHsc','/Ox','/std:c++20',
             '/I'+str(Path(sys.base_prefix)/'include'),'/I'+numpy.get_include(),
             '/I'+str(root),'/I'+str(src/'src_cpp'),
             str(src/'src_python/ldpc/bplsd_decoder/_bplsd_decoder.cpp'),'/link',
             '/LIBPATH:'+str(Path(sys.base_prefix)/'libs'),'/IMPLIB:'+str(root/'temp.lib'),'/OUT:'+str(pyd)]
        subprocess.run(cmd,cwd=root,env=env,check=True)
        print(pyd,hashlib.sha256(pyd.read_bytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--sdist',type=Path)
    args=p.parse_args()
    build(args.output.resolve(),args.sdist.resolve() if args.sdist else None)
