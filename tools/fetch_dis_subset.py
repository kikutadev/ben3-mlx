import argparse,subprocess,json,concurrent.futures
from pathlib import Path
parser=argparse.ArgumentParser(description='Fetch the eight DIS5K viewer examples used in the frontier study, for local evaluation only.')
parser.add_argument('output',type=Path)
parser.add_argument('--offsets',type=int,nargs='+',default=[0,300],help='Row offsets in each of the four test splits')
args=parser.parse_args()
if any(not 0<=i<500 for i in args.offsets):parser.error('Offsets must be between 0 and 499')
p=args.output
p.mkdir(parents=True,exist_ok=True)
def fetch(pair):
 split,offset=pair
 url=f'https://datasets-server.huggingface.co/rows?dataset=nobg%2FDIS5K&config=default&split={split}&offset={offset}&length=1'
 row=json.loads(subprocess.check_output(['curl','-fsSL','--max-time','30',url]))['rows'][0]['row']
 stem=f'{split}-{offset}'
 for key in ['image','label']:
  subprocess.run(['curl','-fsSL','--retry','1','--max-time','30',row[key]['src'],'-o',str(p/f'{stem}-{key}.jpg')],check=True)
 return {'split':split,'offset':offset,'name':row['image_name'],'image':str(p/f'{stem}-image.jpg'),'label':str(p/f'{stem}-label.jpg')}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 rows=list(ex.map(fetch,[(f'DIS_TE{i}',j) for i in range(1,5) for j in args.offsets]))
(p/'manifest.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
