
"""Tải và kiểm tra bản sao BIO-ACOUSTIC đầy đủ từ GitHub Releases."""
import argparse,getpass,hashlib,json,os,shutil,subprocess,sys,time,urllib.request
from pathlib import Path
REPO='trapham1601/Bio-Acoustic'
TAG='backup-complete-2026-12-13'
BASE=f'https://github.com/{REPO}/releases/download/{TAG}/'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while data:=f.read(8*1024*1024):h.update(data)
    return h.hexdigest()
def download(asset,cache):
    path=cache/asset['name']
    if path.is_file() and path.stat().st_size==asset['size'] and sha(path)==asset['sha256']:
        return path
    for attempt in range(1,4):
        tmp=path.with_name(path.name+'.partial')
        try:
            h=hashlib.sha256();size=0
            req=urllib.request.Request(BASE+asset['name'],headers={'User-Agent':'Bio-Acoustic-Restore'})
            with urllib.request.urlopen(req,timeout=180) as response, tmp.open('wb') as f:
                while data:=response.read(8*1024*1024):
                    f.write(data);h.update(data);size+=len(data)
            if size!=asset['size'] or h.hexdigest()!=asset['sha256']:
                raise RuntimeError('Sai dung lượng hoặc SHA-256: '+asset['name'])
            tmp.replace(path);return path
        except Exception:
            if attempt==3:raise
            time.sleep(attempt*3)
def checked_path(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root):raise RuntimeError('Đường dẫn ngoài thư mục khôi phục: '+relative)
    return path
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',required=True,type=Path,help='Thư mục trống để khôi phục đầy đủ BIO-ACOUSTIC.')
    parser.add_argument('--sevenzip',type=Path,help='Đường dẫn 7z.exe nếu chưa nằm trong PATH.')
    args=parser.parse_args()
    index_path=Path(__file__).with_name('backup-manifest.json')
    index=json.loads(index_path.read_text(encoding='utf-8'))
    if index.get('status')!='VERIFIED':raise RuntimeError('Bản sao chưa được xác nhận hoàn tất.')
    seven=args.sevenzip or shutil.which('7z') or Path(r'C:\Program Files\7-Zip\7z.exe')
    if not Path(seven).is_file():raise RuntimeError('Cần cài 7-Zip hoặc truyền --sevenzip DUONG_DAN_7Z_EXE.')
    target=args.destination.resolve()
    marker=target/'.bio-acoustic-restore.json'
    if target.exists() and any(target.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text()).get('tag')!=TAG:
            raise RuntimeError('Thư mục đích không trống. Hãy chọn thư mục mới để tránh ghi đè dữ liệu.')
    target.mkdir(parents=True,exist_ok=True)
    marker.write_text(json.dumps({'tag':TAG}),encoding='utf-8')
    cache=target/'.goi-khoi-phuc'
    cache.mkdir(exist_ok=True)
    password=None
    manifests=[]
    for group in index['groups']:
        print(f"\n{group['group']}: {group['files']:,} tệp; {len(group['parts'])} phần tải.",flush=True)
        for asset in group['parts']:
            print('Đang tải và kiểm tra '+asset['name'],flush=True)
            download(asset,cache)
        manifest_path=download(group['manifest'],cache)
        manifests.append(json.loads(manifest_path.read_text(encoding='utf-8')))
        if group['encrypted'] and password is None:
            password=getpass.getpass('Mật khẩu gói Archive được cấp riêng khi sao lưu: ')
        command=[str(seven),'x','-y',str(cache/group['parts'][0]['name']),'-o'+str(target)]
        if group['encrypted']:command.append('-p'+password)
        subprocess.run(command,check=True)
    total=0
    for manifest in manifests:
        for relative in manifest['directories']:checked_path(target,relative).mkdir(parents=True,exist_ok=True)
        for item in manifest['files']:
            path=checked_path(target,item['path'])
            if not path.is_file() or path.stat().st_size!=item['size'] or sha(path)!=item['sha256']:
                raise RuntimeError('Tệp khôi phục không khớp: '+item['path'])
            total+=1
        for link in manifest['links']:
            path=target/link['path']
            if not path.is_symlink() or os.readlink(path)!=link['target']:
                raise RuntimeError('Liên kết khôi phục không khớp: '+link['path'])
    (target/'KET_QUA_KHOI_PHUC.json').write_text(json.dumps({'status':'VERIFIED','files':total,'tag':TAG},indent=2),encoding='utf-8')
    print(f'\nĐã khôi phục và đối chiếu SHA-256 của {total:,} tệp tại {target}.')
    print('Các gói tải còn trong .goi-khoi-phuc; có thể dọn chúng sau khi kiểm tra dữ liệu.')
if __name__=='__main__':
    try:main()
    except Exception as error:
        print('KHÔI PHỤC CHƯA HOÀN TẤT: '+str(error),file=sys.stderr)
        sys.exit(1)
