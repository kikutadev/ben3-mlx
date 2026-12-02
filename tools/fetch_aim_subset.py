import argparse,subprocess,json,concurrent.futures
from pathlib import Path
parser=argparse.ArgumentParser(description='Fetch AIM-500 viewer samples for local evaluation only.')
parser.add_argument('output',type=Path)
parser.add_argument('--offsets',nargs='+',type=int,required=True)
args=parser.parse_args()
if any(not 0<=i<500 for i in args.offsets):parser.error('Offsets must be between 0 and 499')
p=args.output;p.mkdir(parents=True,exist_ok=True)
def fetch(i):
 url=f'https://datasets-server.huggingface.co/rows?dataset=nobg%2FAIM-500&config=default&split=test&offset={i}&length=1'
 r=json.loads(subprocess.check_output(['curl','-fsSL','--retry','1','--max-time','25',url]))['rows'][0]['row']
 for k in ('image','mask'):
  subprocess.run(['curl','-fsSL','--retry','1','--max-time','25',r[k]['src'],'-o',str(p/f'{i}-{k}.png')],check=True)
 return dict(offset=i,name=r['image_name'],category=r['category'],type=r['type'],image=str(p/f'{i}-image.png'),mask=str(p/f'{i}-mask.png'))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as e:
 rows=list(e.map(fetch,args.offsets))
(p/'manifest.json').write_text(json.dumps(rows,indent=2))
print([(r['offset'],r['category'],r['type']) for r in rows])
