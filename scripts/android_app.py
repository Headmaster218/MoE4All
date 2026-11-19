#!/usr/bin/env python3
"""Build the small Android host with existing SDK/NDK/JDK tools, without Gradle.
All generated paths must be supplied by the caller. Signing is explicit and local.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, re, shutil, subprocess, tomllib, zipfile
P=pathlib.Path

def main():
 p=argparse.ArgumentParser(__doc__)
 for key in ('sdk','jdk','ndk','native-lib','work','output','keystore'):p.add_argument('--'+key,type=P,required=True)
 p.add_argument('--create-debug-key',action='store_true');p.add_argument('--debug',action='store_true');p.add_argument('--version');p.add_argument('--version-code',type=int);p.add_argument('--api',type=int,default=36)
 p.add_argument('--npu-runtime',type=P,help='Optional pinned native Hexagon runtime directory containing lib/ and LICENSE')
 a=p.parse_args();root=P(__file__).resolve().parents[1]
 if a.version is None:a.version=tomllib.loads((root/'Cargo.toml').read_text(encoding='utf-8'))['workspace']['package']['version']
 if a.version_code is None:
  match=re.fullmatch(r'(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?',a.version)
  if not match:raise ValueError('Invalid Android version')
  major,minor,patch=map(int,match.groups()[:3]);suffix=match.group(4);iteration=re.search(r'(\d+)$',suffix or '')
  a.version_code=major*1000000+minor*10000+patch*100+(min(int(iteration.group()),98) if iteration else 1 if suffix else 99)
 source=root/'android/app/src/main';work=a.work.resolve();work.mkdir(parents=True,exist_ok=True);a.output.parent.mkdir(parents=True,exist_ok=True)
 env=os.environ.copy();env.update(TEMP=str(work),TMP=str(work),TMPDIR=str(work))
 java=a.jdk/'bin'/('java.exe' if os.name=='nt' else 'java');javac=a.jdk/'bin'/('javac.exe' if os.name=='nt' else 'javac');keytool=a.jdk/'bin'/('keytool.exe' if os.name=='nt' else 'keytool')
 def find(base,filename):
  found=sorted(base.rglob(filename));
  if not found:raise RuntimeError(f'{filename} missing below {base}')
  return found[-1]
 android=a.sdk/'platforms'/f'android-{a.api}'/'android.jar'
 if not android.is_file():android=find(a.sdk/f'platforms-android-{a.api}','android.jar')
 toolbase=a.sdk/'build-tools'/'36.0.0'
 if not toolbase.is_dir():toolbase=a.sdk/'build-tools-36.0.0'
 tools=find(toolbase,'aapt2.exe' if os.name=='nt' else 'aapt2').parent
 ndkhost='windows-x86_64' if os.name=='nt' else 'linux-x86_64';bin=a.ndk/'toolchains/llvm/prebuilt'/ndkhost/'bin'
 def run(args):subprocess.run([str(v) for v in args],check=True,env=env,cwd=work)
 assets=work/'assets';assets.mkdir(exist_ok=True)
 for name in ('index.html','style.css','schema.js','host.js','app.js','icon.svg'):
  item=root/'ui/engine'/name
  if not item.is_file():raise RuntimeError(f'Shared Engine UI asset missing: {name}')
  if name=='index.html':
   text=item.read_text(encoding='utf-8').replace('<script src="host.js">','<script src="android-host.js"></script><script src="host.js">')
   (assets/name).write_text(text,encoding='utf-8')
  else:shutil.copy2(item,assets/name)
 shutil.copy2(source/'assets/android-host.js',assets/'android-host.js')
 if a.npu_runtime:
  dsp=assets/'npu';dsp.mkdir(exist_ok=True)
  for name in ('libggml-htp-v73.so','libggml-htp-v75.so'):shutil.copy2(a.npu_runtime/'lib'/name,dsp/name)
  legal=assets/'legal';legal.mkdir(exist_ok=True);shutil.copy2(a.npu_runtime/'LICENSE-llama.cpp.txt',legal/'LICENSE.ggml')
 resources=work/'resources.zip';unsigned=work/'unsigned.apk';classes=work/'classes';classes.mkdir(exist_ok=True);generated=work/'generated';generated.mkdir(exist_ok=True)
 run([tools/('aapt2.exe' if os.name=='nt' else 'aapt2'),'compile','--dir',source/'res','-o',resources])
 run([tools/('aapt2.exe' if os.name=='nt' else 'aapt2'),'link','-o',unsigned,'-I',android,'--manifest',source/'AndroidManifest.xml','--java',generated,'--min-sdk-version','28','--target-sdk-version',str(a.api),'--version-code',str(a.version_code),'--version-name',a.version,'-A',assets,resources]+(['--debug-mode'] if a.debug else []))
 package=generated/'com/moe4all/engine';package.mkdir(parents=True,exist_ok=True);(package/'BuildConfig.java').write_text('package com.moe4all.engine; public final class BuildConfig {public static final boolean DEBUG='+str(a.debug).lower()+';}',encoding='utf-8')
 sources=sorted((source/'java').rglob('*.java'))+sorted(generated.rglob('*.java'));arguments=work/'javac.args'
 arguments.write_text('\n'.join('"'+str(v).replace('\\','/')+'"' for v in ['-encoding','UTF-8','-source','8','-target','8','-bootclasspath',str(android)+os.pathsep+str(tools/'core-lambda-stubs.jar'),'-d',classes,*sources]),encoding='utf-8')
 run([javac,'@'+str(arguments)])
 jar=work/'classes.jar'
 with zipfile.ZipFile(jar,'w',zipfile.ZIP_DEFLATED)as z:
  for item in classes.rglob('*.class'):z.write(item,item.relative_to(classes).as_posix())
 dex=work/'dex';dex.mkdir(exist_ok=True)
 run([java,'-Xmx512m','-cp',tools/'lib/d8.jar','com.android.tools.r8.D8','--min-api','28','--lib',android,'--output',dex,jar])
 libs=work/'lib/arm64-v8a';libs.mkdir(parents=True,exist_ok=True);shutil.copy2(a.native_lib,libs/'libmoe4all_android.so')
 if a.npu_runtime:
  for name in ('libggml-base.so','libggml-hexagon.so'):
   shutil.copy2(a.npu_runtime/'lib'/name,libs/name)
   run([bin/('llvm-strip.exe' if os.name=='nt' else 'llvm-strip'),'--strip-unneeded',libs/name])
 run([bin/('llvm-strip.exe' if os.name=='nt' else 'llvm-strip'),'--strip-unneeded',libs/'libmoe4all_android.so'])
 cxx=a.ndk/'toolchains/llvm/prebuilt'/ndkhost/'sysroot/usr/lib/aarch64-linux-android/libc++_shared.so';shutil.copy2(cxx,libs/'libc++_shared.so')
 run([bin/('llvm-strip.exe' if os.name=='nt' else 'llvm-strip'),'--strip-unneeded',libs/'libc++_shared.so'])
 clang=bin/('clang.exe' if os.name=='nt' else 'clang')
 run([clang,'--target=aarch64-linux-android28','-shared','-fPIC','-Os','-Wl,-z,max-page-size=16384','-Wl,-z,common-page-size=16384','-Wl,-z,defs',source/'cpp/bridge.c','-I'+str(root/'crates/infr-android/include'),'-L'+str(libs),'-lmoe4all_android','-o',libs/'libmoe4all_jni.so'])
 with zipfile.ZipFile(unsigned,'a',zipfile.ZIP_DEFLATED) as z:
  for item in dex.glob('*.dex'):z.write(item,item.name)
  for name in ('LICENSE','LICENSE-MIT','NOTICE'):z.write(root/name,'assets/legal/'+name)
  z.write(a.ndk/'NOTICE','assets/legal/NOTICE.ndk')
  z.write(a.ndk/'toolchains/llvm/prebuilt'/ndkhost/'NOTICE','assets/legal/NOTICE.toolchain')
  for item in libs.glob('*.so'):z.write(item,'lib/arm64-v8a/'+item.name)
 aligned=work/'aligned.apk';run([tools/('zipalign.exe' if os.name=='nt' else 'zipalign'),'-f','-P','16','4',unsigned,aligned])
 if not a.keystore.exists():
  if not a.create_debug_key:raise RuntimeError('Signing key absent; create explicitly with --create-debug-key for local testing')
  a.keystore.parent.mkdir(parents=True,exist_ok=True)
  run([keytool,'-genkeypair','-keystore',a.keystore,'-storepass','android','-keypass','android','-alias','androiddebugkey','-keyalg','RSA','-keysize','2048','-validity','10000','-dname','CN=MoE4All Local Test,O=MoE4All,C=CN'])
 run([java,'-jar',tools/'lib/apksigner.jar','sign','--ks',a.keystore,'--ks-key-alias','androiddebugkey','--ks-pass','pass:android','--key-pass','pass:android','--out',a.output,aligned])
 run([java,'-jar',tools/'lib/apksigner.jar','verify','--verbose',a.output]);run([tools/('zipalign.exe' if os.name=='nt' else 'zipalign'),'-c','-P','16','4',a.output])
 manifest={'apk':a.output.name,'bytes':a.output.stat().st_size,'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'version':a.version,'abi':'arm64-v8a','min_sdk':28,'target_sdk':a.api,'signing':'local-debug','webview':'system','models_bundled':False,'hexagon':bool(a.npu_runtime),'dsp_architectures':[73,75] if a.npu_runtime else []}
 a.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print(json.dumps(manifest))
if __name__=='__main__':main()
