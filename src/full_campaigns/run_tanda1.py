"""BB144 T3 Z only. The parent commits one complete, blinded lot per transaction."""
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import msvcrt
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import time
import traceback
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "source"))
import g3_calibracion_500 as g
import numpy as np

METHODS = ("mlc","global_bp","uf","relay","lee","local_bp","local_relay")
FILTERS = ("mlc","lee","xie","size","fallback")
QUOTAS = (5,10,20,"native")
COSTS = ("growth","mlc","local_bp","local_relay","global_bp","uf","lee","relay","xie_0.5")
PHASES = ("evaluation","validation")
NLOTS = 20000


def digest(data):
	return hashlib.sha256(data).hexdigest()


def file_hash(path):
	with path.open("rb") as f:
		return hashlib.file_digest(f,"sha256").hexdigest()


def write_json(path,data):
	tmp = path.with_suffix(".tmp")
	tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
	os.replace(tmp,path)


def init_worker(ready):
	global model, circuit, plan, last_geometry
	plan=json.loads((HERE/"manifest.json").read_text(encoding="utf-8"))
	g.init(HERE,True,ready)
	model=g.engines["Z"]
	circuit=g.engines["XZ"].m.circuit
	grow=model.growth.grow
	def tracked(syn):
		global last_geometry
		islands, info=grow(syn)
		last_geometry=(max((len(x.dets) for x in islands),default=0),
					   max((len(x.mechs) for x in islands),default=0))
		return islands,info
	model.growth.grow=tracked


def make_masks(a):
	flags=a["flags"]
	fb=a["fallback"]
	valid=a["valid"]
	# Highest risk last. Each tuple is listed in increasing key priority.
	keys=[(a["island_score"],fb,~valid[:,0]),(a["lee_score"],~valid[:,4]),
		  (flags,~valid[:,3]),(a["geometry"][:,0],~valid[:,0]),
		  (np.where(fb,0.,a["island_score"]),fb,~valid[:,0])]
	masks=np.ones((len(FILTERS),len(QUOTAS),100),bool)
	ties_used=np.zeros((len(FILTERS),len(QUOTAS)),np.uint8)
	for m,scores in enumerate(keys):
		order=np.lexsort((a["ties"],*scores))[::-1]
		for qi,q in enumerate((5,10,20,int(flags.sum()))):
			masks[m,qi,order[:q]]=False
			if 0<q<100:
				border=order[q-1]
				equal=np.logical_and.reduce([s==s[border] for s in scores])
				if equal[order[q]]:
					ties_used[m,qi]=int(equal[order[:q]].sum())
	assert np.all(masks.sum(axis=2)==np.array([95,90,80,100-flags.sum()]))
	assert np.array_equal(~masks[2,3],flags)
	return masks,ties_used


def decode_lot(syn,seeds,ties):
	a=dict(pred=np.empty((100,7),np.uint16),valid=np.empty((100,7),bool),
		   flags=np.empty(100,bool),later_invalid=np.empty(100,bool),fallback=np.empty(100,bool),
		   island_score=np.empty(100),lee_score=np.empty(100),geometry=np.empty((100,2),np.uint16),
		   costs=np.empty((100,len(COSTS)),np.float32),calls=np.empty((100,6),np.uint32),
		   ties=np.asarray(ties,np.uint8),seeds=seeds,empty=~syn.any(axis=1))
	for i,s in enumerate(syn):
		marks,costs,calls=model.run(s,seeds[i],(.5,))
		a["pred"][i]=[marks[m][0] for m in METHODS]
		a["valid"][i]=[marks[m][1] for m in METHODS]
		a["fallback"][i],a["island_score"][i]=marks["island_score"]
		a["flags"][i],a["later_invalid"][i]=marks["xie_0.5"]
		a["lee_score"][i]=marks["lee_score"]
		a["geometry"][i]=last_geometry
		a["costs"][i]=[costs[m] for m in COSTS]
		a["calls"][i]=[*calls["relay"],*calls["xie_0.5"],*calls["local_relay"]]
	a["masks"],a["ties_used"]=make_masks(a)
	a["masks"]=np.packbits(a["masks"],axis=2,bitorder="little")
	return a


def lot(args):
	phase,j=args
	streams=plan["streams"][phase]
	full,obs=circuit.compile_detector_sampler(seed=streams["stim_base"]+j).sample(100,separate_observables=True)
	aux=np.random.default_rng(streams["aux_base"]+j)
	seeds=aux.integers(0,2**63,100,dtype=np.uint64)
	ties=aux.permutation(100)
	syn=np.ascontiguousarray(full[:,g.xz_model.Z_IDS],dtype=np.uint8)
	a=decode_lot(syn,seeds,ties)
	a["phase"],a["lot"]=phase,j
	a["syndrome_hash"]=digest(syn.tobytes())
	a["paired_hash"]=digest(np.packbits(full,axis=1,bitorder="little").tobytes())
	if phase=="evaluation" and j<500:
		a["paired_XZ"]=np.packbits(full,axis=1,bitorder="little")
	blind=zlib.compress(pickle.dumps(a,protocol=5),1)
	truth=np.packbits(obs,axis=1,bitorder="little").tobytes()
	return phase,j,blind,truth,digest(blind+truth)


def warm():
	return os.getpid()


def database(path):
	db=sqlite3.connect(path,timeout=60)
	db.execute("pragma journal_mode=WAL")
	db.execute("pragma synchronous=FULL")
	db.execute("create table if not exists meta (name text primary key, value text not null)")
	db.execute("create table if not exists lots (phase text not null, id integer not null check(id>=0 and id<20000), blind blob not null, truth blob not null check(length(truth)=200), sha text not null, primary key(phase,id)) without rowid")
	db.commit()
	return db


def main():
	path=HERE/"manifest.json"
	manifest=json.loads(path.read_text(encoding="utf-8"))
	for name,sha in manifest["hashes"].items():
		assert file_hash(HERE/name)==sha,name
	lock=(HERE/"writer.lock").open("a+b")
	lock.seek(0)
	msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
	db=database(HERE/"checkpoints.sqlite3")
	h=file_hash(path)
	with db:
		db.execute("insert or ignore into meta values ('manifest_sha',?)",(h,))
	assert db.execute("select value from meta where name='manifest_sha'").fetchone()==(h,)
	progress=HERE/"status.json"
	prior=json.loads(progress.read_text()) if progress.exists() else {}
	used=prior.get("elapsed_seconds",0.)
	start=time.monotonic()
	counts={p:db.execute("select count(*) from lots where phase=?",(p,)).fetchone()[0] for p in PHASES}
	peak=prior.get("peak_rss_mib",0.)
	def status(state):
		nonlocal peak
		root=g.psutil.Process()
		rss=0
		for child in [root,*root.children(recursive=True)]:
			try: rss+=child.memory_info().rss
			except g.psutil.NoSuchProcess: pass
		peak=max(peak,rss/2**20)
		write_json(progress,dict(state=state,lots=counts,elapsed_seconds=used+time.monotonic()-start,
								 peak_rss_mib=peak,updated_unix=time.time(),manifest_sha=h))
	try:
		status("running")
		ctx=mp.get_context("spawn")
		for phase in PHASES:
			completed={r[0] for r in db.execute("select id from lots where phase=?",(phase,))}
			todo=iter(j for j in range(NLOTS) if j not in completed)
			if len(completed)==NLOTS: continue
			ready=ctx.Queue()
			with cf.ProcessPoolExecutor(8,mp_context=ctx,initializer=init_worker,initargs=(ready,)) as pool:
				warmups=[pool.submit(warm) for _ in range(8)]
				pending={}
				def submit():
					j=next(todo,None)
					if j is not None: pending[pool.submit(lot,(phase,j))]=j
				for _ in range(min(16,NLOTS-len(completed))): submit()
				threads=[ready.get(timeout=180) for _ in range(8)]
				for job in warmups: job.result()
				assert all(n==1 for _,libs in threads for _,n in libs),threads
				with db:
					db.execute("insert or replace into meta values (?,?)",(phase+"_threads",json.dumps(threads)))
				while pending:
					done,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED,timeout=45)
					for fut in done:
						expected=pending.pop(fut)
						row=fut.result()
						assert row[:2]==(phase,expected)
						with db: db.execute("insert into lots values (?,?,?,?,?)",row)
						counts[phase]+=1
						if counts[phase]%50==0: status("running")
					if used+time.monotonic()-start < manifest["wall_limit_hours"]*3600:
						for _ in done: submit()
				status("running")
			if counts[phase]!=NLOTS:
				status("time_limit")
				return
		db.execute("pragma wal_checkpoint(truncate)")
		status("complete")
	except BaseException:
		status("error")
		raise
	finally:
		db.close()
		lock.close()


if __name__=="__main__":
	main()
