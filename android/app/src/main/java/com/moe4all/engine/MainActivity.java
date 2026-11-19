package com.moe4all.engine;
import android.app.*;
import android.os.*;
import android.content.*;
import android.content.res.Configuration;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;
import android.webkit.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.*;
import org.json.*;
public final class MainActivity extends Activity {
  static final String ORIGIN="https://appassets.androidplatform.net";
  WebView web;
  final ExecutorService workers=Executors.newFixedThreadPool(3);
  android.content.SharedPreferences prefs;
  ReportManager reports;
  DownloadTask downloads;
  private static final int PICK_MODEL=10, EXPORT_MODEL=11, PICK_DIRECTORY=12, PICK_WEB_FILE=13, EXPORT_CONFIG=14;
  private ValueCallback<Uri[]> webFileCallback;
  private String configExportCallback, configExportText;
  private String modelSelectionCallback, exportSelectionCallback;
  private String selectionKey="model", directoryCallback, directoryKey="download_dir";
  private volatile boolean alive=true;
  private boolean pageReady, keyboardVisible;
  private boolean keepRuntimeScreen;
  private JSONObject queuedModelSelection;
  private String queuedSelectionError;
  private android.content.SharedPreferences.OnSharedPreferenceChangeListener selectionListener;
  static JSONObject obj(String text)throws Exception{
    return new JSONObject(text);
  }
  static JSONObject action(String action)throws Exception{
    return new JSONObject().put("action",action);
  }
  private JSONObject localNetworkInfo() throws Exception {
    JSONArray addresses = new JSONArray();
    java.util.Set<String> found = new java.util.LinkedHashSet<>();
    android.net.ConnectivityManager manager = getSystemService(android.net.ConnectivityManager.class);
    if (manager != null) {
      for (android.net.Network network : manager.getAllNetworks()) {
        android.net.NetworkCapabilities caps = manager.getNetworkCapabilities(network);
        if (caps == null || caps.hasTransport(android.net.NetworkCapabilities.TRANSPORT_VPN)
            || (!caps.hasTransport(android.net.NetworkCapabilities.TRANSPORT_WIFI)
            && !caps.hasTransport(android.net.NetworkCapabilities.TRANSPORT_ETHERNET))) continue;
        android.net.LinkProperties properties = manager.getLinkProperties(network);
        if (properties == null) continue;
        for (android.net.LinkAddress link : properties.getLinkAddresses()) {
          java.net.InetAddress address = link.getAddress();
          if (address instanceof java.net.Inet4Address && !address.isLoopbackAddress()
              && !address.isLinkLocalAddress()) found.add(address.getHostAddress());
        }
      }
    }
    for (String address : found) addresses.put(address);
    return new JSONObject().put("addresses", addresses);
  }
  @Override public void onCreate(Bundle saved){
    if((getResources().getConfiguration().uiMode&Configuration.UI_MODE_NIGHT_MASK)!=Configuration.UI_MODE_NIGHT_YES)setTheme(android.R.style.Theme_Material_Light_NoActionBar);
    super.onCreate(saved);
    if(saved!=null){
      modelSelectionCallback=saved.getString("model_selection_callback");
      exportSelectionCallback=saved.getString("export_selection_callback");
      selectionKey=saved.getString("selection_key","model");
      directoryCallback=saved.getString("directory_callback");
      directoryKey=saved.getString("directory_key","download_dir");
    }
    prefs=getSharedPreferences("engine",MODE_PRIVATE);
    selectionListener=(preferences,key)->{if("model".equals(key))publishSavedModel();};
    prefs.registerOnSharedPreferenceChangeListener(selectionListener);
    reports=new ReportManager(this);
    downloads=new DownloadTask(this);
    applySystemTheme();
    web=new WebView(this);
    web.setBackgroundColor((getResources().getConfiguration().uiMode&Configuration.UI_MODE_NIGHT_MASK)==Configuration.UI_MODE_NIGHT_YES?0xff191b1b:0xfff5f6f3);
    WebSettings settings=web.getSettings();
    settings.setJavaScriptEnabled(true);
    settings.setDomStorageEnabled(true);
    settings.setAllowFileAccess(false);
    settings.setAllowContentAccess(true); // Only explicit user-selected file uploads; navigation remains intercepted.
    settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
    if(Build.VERSION.SDK_INT>=33)settings.setAlgorithmicDarkeningAllowed(false);
    settings.setSupportZoom(false);
    settings.setUseWideViewPort(true);
    settings.setLoadWithOverviewMode(false);
    web.setWebChromeClient(new WebChromeClient(){
      @Override public boolean onShowFileChooser(WebView view,ValueCallback<Uri[]> callback,FileChooserParams params){
        if(webFileCallback!=null)webFileCallback.onReceiveValue(null);
        webFileCallback=callback;
        try{startActivityForResult(params.createIntent(),PICK_WEB_FILE);}catch(Exception error){webFileCallback=null;callback.onReceiveValue(null);emit("notice","无法打开文件选择器 / File picker unavailable");}
        return true;
      }
      @Override public boolean onJsConfirm(WebView v,String url,String message,JsResult result){
        new AlertDialog.Builder(MainActivity.this).setMessage(message).setPositiveButton("确定 / OK",(d,w)->result.confirm()).setNegativeButton("取消 / Cancel",(d,w)->result.cancel()).setOnCancelListener(d->result.cancel()).show();return true;
      }
    });
    web.setWebContentsDebuggingEnabled(BuildConfig.DEBUG);
    web.setWebViewClient(new WebViewClient(){
      @Override public void onPageStarted(WebView view,String url,android.graphics.Bitmap icon){pageReady=false;}
      @Override public void onPageFinished(WebView view,String url){view.evaluateJavascript("typeof Promise!=='undefined' && typeof Array.prototype.at==='function' && typeof Array.prototype.findLast==='function' && typeof String.prototype.replaceAll==='function'",result->{if("false".equals(result))new AlertDialog.Builder(MainActivity.this).setTitle("请更新系统 WebView / Update system WebView").setMessage("在应用商店更新 Android System WebView 或 Chrome，然后重新打开。 / Update Android System WebView or Chrome in your app store, then reopen the app.").setPositiveButton("知道了 / OK",(d,w)->finish()).show();});}
      @Override public WebResourceResponse shouldInterceptRequest(WebView view,WebResourceRequest request){
        Uri uri=request.getUrl();if(!ORIGIN.equals(uri.getScheme()+"://"+uri.getAuthority()))return new WebResourceResponse("text/plain","UTF-8",new ByteArrayInputStream(new byte[0]));String name=uri.getPath().substring(1);if(name.isEmpty())name="index.html";if(name.contains("..")||!name.matches("[a-zA-Z0-9._/-]+"))return null;try{
          return new WebResourceResponse(name.endsWith(".css")?"text/css":name.endsWith(".js")?"application/javascript":name.endsWith(".svg")?"image/svg+xml":"text/html","UTF-8",getAssets().open(name));
        }
        catch(IOException e){
          return new WebResourceResponse("text/plain","UTF-8",new ByteArrayInputStream(new byte[0]));
        }
      }
      @Override public boolean shouldOverrideUrlLoading(WebView view,WebResourceRequest request){
        Uri u=request.getUrl();if(ORIGIN.equals(u.getScheme()+"://"+u.getAuthority()))return false;open(u.toString());return true;
      }
    });
    web.addJavascriptInterface(new Bridge(),"Android");
    android.widget.FrameLayout content=new android.widget.FrameLayout(this);
    content.addView(web,new android.widget.FrameLayout.LayoutParams(-1,-1));
    if(Build.VERSION.SDK_INT>=30)getWindow().setDecorFitsSystemWindows(false);
    else getWindow().getDecorView().setSystemUiVisibility(android.view.View.SYSTEM_UI_FLAG_LAYOUT_STABLE|android.view.View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN|android.view.View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
    content.setOnApplyWindowInsetsListener((view,insets)->{
      int left,top,right,bottom;
      if(Build.VERSION.SDK_INT>=30){
        android.graphics.Insets bars=insets.getInsets(android.view.WindowInsets.Type.systemBars());
        android.graphics.Insets ime=insets.getInsets(android.view.WindowInsets.Type.ime());
        left=bars.left;top=bars.top;right=bars.right;bottom=Math.max(bars.bottom,ime.bottom);
        keyboardVisible=insets.isVisible(android.view.WindowInsets.Type.ime());
      }else{
        left=insets.getSystemWindowInsetLeft();top=insets.getSystemWindowInsetTop();right=insets.getSystemWindowInsetRight();bottom=insets.getSystemWindowInsetBottom();
        keyboardVisible=bottom>100*getResources().getDisplayMetrics().density;
      }
      // Insets belong to the container, so they also constrain the WebView's CSS viewport.
      view.setPadding(left,top,right,bottom);
      emit("keyboard",keyboardVisible);
      return Build.VERSION.SDK_INT>=30?android.view.WindowInsets.CONSUMED:insets.consumeSystemWindowInsets();
    });
    setContentView(content);
    content.requestApplyInsets();
    content.post(this::applySystemTheme);
    if(Build.VERSION.SDK_INT>=33)getOnBackInvokedDispatcher().registerOnBackInvokedCallback(android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT,this::onBackPressed);
    web.loadUrl(ORIGIN+"/index.html");
  }
  static String jsonValue(Object value){
    String array=new JSONArray().put(value).toString();
    return array.substring(1,array.length()-1);
  }
  void emit(String event,Object value){
    if(!alive)return;
    runOnUiThread(()->{
      if(!alive)return;
      if("model_selected".equals(event)&&!pageReady){queuedModelSelection=(JSONObject)value;return;}
      if("model_selection_error".equals(event)&&!pageReady){queuedSelectionError=String.valueOf(value);return;}
      if("keyboard".equals(event)&&!pageReady)return;
      web.evaluateJavascript("window.nativeEvent&&window.nativeEvent("+JSONObject.quote(event)+","+jsonValue(value)+")",null);
    });
  }
  void reply(String id,Object value,Exception error){
    if(id==null)return;
    JSONObject envelope=new JSONObject();
    try{
      envelope.put("ok",error==null);
      envelope.put(error==null?"result":"error",error==null?value:error.getMessage());
    }
    catch(Exception ignored){
    }
    emit("reply",new JSONArray().put(id).put(envelope));
  }
  void open(String url){
    try{
      Uri u=Uri.parse(url);
      if(!"https".equals(u.getScheme())&&!"http".equals(u.getScheme()))throw new Exception("Only web links can be opened");
      runOnUiThread(()->{
        try{
          startActivity(new Intent(Intent.ACTION_VIEW,u));
        }
        catch(Exception e){
          emit("notice","无法打开浏览器 / No browser available");
        }
      });
    }
    catch(Exception e){
      emit("notice",e.getMessage());
    }
  }
  void clipboard(String text){
    ((android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("MoE4All",text));
  }
  String displayName(Uri uri){
    String name=null;
    try(Cursor c=getContentResolver().query(uri,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){
      if(c!=null&&c.moveToFirst())name=c.getString(0);
    }catch(Exception ignored){}
    if(name==null||name.trim().isEmpty()){
      name=uri.getLastPathSegment();
      if(name!=null)name=name.substring(name.lastIndexOf('/')+1);
    }
    return name==null||name.trim().isEmpty()?"model.gguf":name;
  }
  JSONObject selected(Uri uri)throws Exception{
    if(uri==null||!("content".equals(uri.getScheme())||"file".equals(uri.getScheme())))throw new Exception("未收到可读取的模型文件 / No readable model file was returned");
    String name=displayName(uri);
    if(!name.toLowerCase(java.util.Locale.ROOT).endsWith(".gguf"))throw new Exception("请选择 GGUF 模型文件 / Choose a GGUF model file");
    JSONObject model=new JSONObject().put("uri",uri.toString()).put("name",name);
    try(ParcelFileDescriptor descriptor=getContentResolver().openFileDescriptor(uri,"r")){
      if(descriptor==null)throw new IOException("No descriptor");
      long bytes=descriptor.getStatSize();
      if(bytes==0)throw new IOException("Empty file");
      if(bytes>0)model.put("bytes",bytes);
    }catch(IOException|SecurityException error){throw new Exception("无法读取模型，请重新选择本地 GGUF 文件 / Cannot read the model; select a local GGUF file again",error);}
    return model;
  }
  void publishSavedModel(){
    if(prefs==null)return;
    try{JSONObject model=new JSONObject(prefs.getString("model","{}"));if(!model.optString("uri").isEmpty())emit("model_selected",new JSONObject().put("model",model).put("focus_settings",false));}catch(Exception error){emit("notice","模型设置读取失败，请重新选择 / Could not restore model selection; choose the file again");}
  }
  void completeModelSelection(String callback,JSONObject model,String key)throws Exception{
    if("model".equals(key))remember(model);else prefs.edit().putString("source:"+key,model.toString()).apply();
    emit("model_selected",new JSONObject().put("model",model).put("key",key).put("focus_settings",true));
    reply(callback,model,null);
  }
  void selectionFailed(String callback,Exception error){
    reply(callback,null,error);
    emit("model_selection_error",error.getMessage()==null?"模型选择失败 / Model selection failed":error.getMessage());
  }
  static java.util.ArrayList<Uri> resultUris(Intent data){
    java.util.LinkedHashSet<Uri> uris=new java.util.LinkedHashSet<>();
    if(data!=null){
      if(data.getData()!=null)uris.add(data.getData());
      ClipData clips=data.getClipData();
      if(clips!=null){
        if(clips.getItemCount()>256)throw new IllegalArgumentException("Too many selected files");
        for(int i=0;i<clips.getItemCount();i++){Uri uri=clips.getItemAt(i).getUri();if(uri!=null)uris.add(uri);}
      }
    }
    return new java.util.ArrayList<>(uris);
  }
  void remember(JSONObject model)throws Exception{
    JSONArray old=new JSONArray(prefs.getString("models","[]")),all=new JSONArray().put(model);
    for(int i=0;i<old.length()&&all.length()<20;i++)if(!old.getJSONObject(i).optString("uri").equals(model.optString("uri")))all.put(old.get(i));
    prefs.edit().putString("models",all.toString()).putString("model",model.toString()).apply();
  }
  final class Bridge {
    @JavascriptInterface public void post(String id,String text){
      if(text.length()>512*1024){
        reply(id,null,new Exception("Request exceeds 512 KiB"));
        return;
      }
      workers.execute(()->{
        try{
          JSONObject request=obj(text);String type=request.getString("type");Object answer; switch(type){
            case "bootstrap": {
              NpuRuntime.prepare(MainActivity.this);
              NativeBridge.app(action("initialize").put("data_root",getFilesDir().getAbsolutePath()).put("cache_root",getCacheDir().getAbsolutePath()).put("native_library_dir",getApplicationInfo().nativeLibraryDir));
              JSONObject caps;
              try{caps=NativeBridge.app(action("capabilities"));}catch(Exception unsupported){caps=new JSONObject().put("llm",true).put("vision",false).put("embedding",false).put("transcription",false).put("speech",false).put("max_new_tokens",32768);}
              caps.put("max_parallel",4);
              JSONObject selectedSources=new JSONObject().put("model",obj(prefs.getString("model","{}")));
              for(String key:new String[]{"vision_projector","embedding_model","transcription_model","speech_model"})selectedSources.put(key,obj(prefs.getString("source:"+key,"{}")));
              answer=new JSONObject().put("version",NativeBridge.value(obj("{\"operation\":\"version\"}"))).put("preferences",obj(prefs.getString("preferences","{}"))).put("models",new JSONArray(prefs.getString("models","[]"))).put("model",obj(prefs.getString("model","{}"))).put("selected_sources",selectedSources).put("capabilities",caps).put("network",localNetworkInfo()).put("pending",reports.hasPending()).put("theme",(getResources().getConfiguration().uiMode&Configuration.UI_MODE_NIGHT_MASK)==Configuration.UI_MODE_NIGHT_YES?"dark":"light").put("reminder",reminder());break;
            }
            case "ui_ready":runOnUiThread(()->{
              pageReady=true;
              if(queuedModelSelection!=null){JSONObject selection=queuedModelSelection;queuedModelSelection=null;emit("model_selected",selection);}
              publishSavedModel();emit("keyboard",keyboardVisible);
              if(queuedSelectionError!=null){String error=queuedSelectionError;queuedSelectionError=null;emit("model_selection_error",error);}
            });answer=true;break;
            case "select_model":{
              JSONArray history=new JSONArray(prefs.getString("models","[]"));JSONObject chosen=null;
              for(int i=0;i<history.length();i++)if(request.getString("uri").equals(history.getJSONObject(i).optString("uri"))){chosen=selected(Uri.parse(request.getString("uri")));break;}
              if(chosen==null)throw new Exception("请重新选择模型文件 / Select the model file again");
              remember(chosen);answer=chosen;break;
            }
            case "foundation":answer=NativeBridge.value(request.getJSONObject("request"));break; case "native": {
              JSONObject command=request.getJSONObject("request");if("load".equals(command.optString("action"))){
                runOnUiThread(()->{
                  if(Build.VERSION.SDK_INT>=33&&checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)!=android.content.pm.PackageManager.PERMISSION_GRANTED)requestPermissions(new String[]{
                    android.Manifest.permission.POST_NOTIFICATIONS
                  },25);
                });EngineService.start(MainActivity.this);answer=loadWithSources(command);
              }
              else {answer=NativeBridge.app(command);if("status".equals(command.optString("action")))runtimeScreen((JSONObject)answer);}break;
            }
            case "network_info":answer=localNetworkInfo();break;
            case "pick_directory":runOnUiThread(()->{
              if(directoryCallback!=null){reply(id,null,new Exception("目录选择器已打开 / Directory picker already open"));return;}
              directoryCallback=id;directoryKey=request.optString("key","download_dir");
              try{startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_WRITE_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION|Intent.FLAG_GRANT_PREFIX_URI_PERMISSION),PICK_DIRECTORY);}catch(Exception error){directoryCallback=null;reply(id,null,error);}
            });return;
            case "check_update":answer=AppUpdates.check(MainActivity.this);break;
            case "export_config":{
              final String textToSave=request.getString("text");if(textToSave.getBytes(StandardCharsets.UTF_8).length>256*1024)throw new Exception("Configuration exceeds 256 KiB");
              runOnUiThread(()->{if(configExportCallback!=null){reply(id,null,new Exception("保存窗口已打开 / Save picker already open"));return;}configExportCallback=id;configExportText=textToSave;try{startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/json").putExtra(Intent.EXTRA_TITLE,"moe4all-ui-config.json"),EXPORT_CONFIG);}catch(Exception error){configExportCallback=null;configExportText=null;reply(id,null,error);}});return;
            }
            case "defer_update":prefs.edit().putLong("update_after",System.currentTimeMillis()+request.optLong("days",0)*86400000L).apply();answer=true;break;
            case "save_preferences":prefs.edit().putString("preferences",request.getJSONObject("value").toString()).apply();answer=true;break; case "pick_model":runOnUiThread(()->{
              if(modelSelectionCallback!=null){reply(id,null,new Exception("文件选择器已打开 / File picker already open"));return;}selectionKey=request.optString("key","model");modelSelectionCallback=id;Intent picker=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("application/*").putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true).addCategory(Intent.CATEGORY_OPENABLE).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);try{
                startActivityForResult(picker,PICK_MODEL);
              }
              catch(Exception e){
                modelSelectionCallback=null;selectionFailed(id,e);
              }
            });return; case "open":open(request.getString("url"));answer=true;break; case "copy":clipboard(request.getString("text"));answer=true;break; case "save_report":reports.queue(request.getString("path"));answer=reports.details();break; case "upload":answer=reports.begin(request.optBoolean("confirmed"));break; case "upload_status":answer=reports.status();break; case "select_report":reports.select(request.getString("path"));answer=reports.details();break; case "report_details":answer=reports.details();break; case "receipt":answer=reports.receipt();break; case "upload_pause":reports.pause();answer=true;break; case "github":answer=reports.github(request.optBoolean("confirmed"));break; case "share_report":answer=reports.share();break; case "reminder_shown":prefs.edit().putString("seen_version",request.getString("version")).putLong("remind_after",System.currentTimeMillis()+48L*60*60*1000).apply();answer=true;break; case "remind_later":prefs.edit().putLong("remind_after",System.currentTimeMillis()+48L*60*60*1000).apply();answer=true;break; case "download":answer=downloads.start(request);break; case "download_status":answer=downloads.status();break; case "download_pause":downloads.pause();answer=true;break; case "download_cancel":downloads.cancel();answer=true;break; case "download_resume":answer=downloads.resume();break; case "export_download":runOnUiThread(()->{
              if(exportSelectionCallback!=null){reply(id,null,new Exception("保存窗口已打开 / Save picker already open"));return;}exportSelectionCallback=id;try{
                startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("application/octet-stream").putExtra(Intent.EXTRA_TITLE,downloads.name()),EXPORT_MODEL);
              }
              catch(Exception e){
                exportSelectionCallback=null;reply(id,null,e);
              }
            });return; case "release_service":{
              JSONObject state=NativeBridge.app(action("status"));if("idle".equals(state.optString("phase")))stopService(new Intent(MainActivity.this,EngineService.class));answer=true;break;
            }
            default:throw new Exception("Unknown Android command");
          }
          reply(id,answer,null);
        }
        catch(Exception|LinkageError error){
          reply(id,null,new Exception(error.getMessage()==null?error.toString():error.getMessage()));
        }
      });
    }
  }
  JSONObject reminder()throws Exception{
    String version=((JSONObject)NativeBridge.value(obj("{\"operation\":\"version\"}"))).getString("engine_version");
    boolean uploaded=version.equals(prefs.getString("uploaded_version",""));
    String seen=prefs.getString("seen_version","");
    boolean fresh=!seen.isEmpty()&&!seen.equals(version);
    return new JSONObject().put("show",!uploaded&&(fresh||System.currentTimeMillis()>=prefs.getLong("remind_after",0))).put("new_version",fresh);
  }
  void runtimeScreen(JSONObject state){
    String phase=state.optString("phase");boolean active="loading".equals(phase)||"benchmarking".equals(phase);
    JSONArray jobs=state.optJSONArray("jobs");if(jobs!=null)for(int i=0;i<jobs.length();i++){JSONObject job=jobs.optJSONObject(i);active|=job!=null&&"chat".equals(job.optString("kind"))&&"running".equals(job.optString("status"));}
    final boolean hold=active;if(keepRuntimeScreen!=hold){keepRuntimeScreen=hold;runOnUiThread(()->{if(alive)web.setKeepScreenOn(hold);});}
  }
  JSONObject loadWithSources(JSONObject command)throws Exception{
    JSONObject options=command.getJSONObject("options");java.util.ArrayList<ParcelFileDescriptor> descriptors=new java.util.ArrayList<>();
    try{
      if(options.optJSONObject("source")!=null)prepareSource(options.getJSONObject("source"),descriptors);
      JSONObject modules=options.optJSONObject("modules");
      if(modules!=null){java.util.Iterator<String> keys=modules.keys();while(keys.hasNext())prepareSource(modules.getJSONObject(keys.next()),descriptors);}
      JSONObject extra=options.optJSONObject("module_options");
      if(extra!=null&&extra.optString("speech_lexicon").startsWith("file:")){
        File folder=new File(Uri.parse(extra.getString("speech_lexicon")).getPath());String allowed=new File(getFilesDir(),"speech-assets").getCanonicalPath()+File.separator;
        if(!folder.getCanonicalPath().startsWith(allowed))throw new Exception("Invalid speech asset directory");extra.put("speech_lexicon",folder.getAbsolutePath());
      }
      return NativeBridge.app(command);
    }finally{for(ParcelFileDescriptor descriptor:descriptors)try{descriptor.close();}catch(IOException ignored){}}
  }
  void prepareSource(JSONObject source,java.util.List<ParcelFileDescriptor> descriptors)throws Exception{
    String text=source.optString("uri");if(text.isEmpty())return;Uri uri=Uri.parse(text);
    if("file".equals(uri.getScheme())){
        File local=new File(uri.getPath());String canonical=local.getCanonicalPath();String external=getExternalFilesDir("models").getCanonicalPath()+File.separator,internal=new File(getFilesDir(),"models").getCanonicalPath()+File.separator;
        if(!canonical.startsWith(external)&&!canonical.startsWith(internal))throw new Exception("Invalid managed model path");source.remove("uri");source.put("path",local.getAbsolutePath());return;
    }
    if(!"content".equals(uri.getScheme()))throw new Exception("Choose a model with the system file picker");
    if(source.optString("name").matches(".*-[0-9]{5}-of-[0-9]{5}\\.gguf"))throw new Exception("分片模型请多选导入全部分片 / Select and import all shards together");
    ParcelFileDescriptor descriptor=getContentResolver().openFileDescriptor(uri,"r");if(descriptor==null)throw new Exception("Cannot open selected model");
      descriptors.add(descriptor);
      byte[] magic=new byte[4];
      int bytes=android.system.Os.pread(descriptor.getFileDescriptor(),magic,0,4,0);
      if(bytes!=4||magic[0]!='G'||magic[1]!='G'||magic[2]!='U'||magic[3]!='F')throw new Exception("所选文件不是有效的 GGUF 模型 / The selected file is not a GGUF model");
      if((getApplicationInfo().flags&android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE)!=0){
        boolean reopen=false;
        try(InputStream probe=new FileInputStream("/proc/self/fd/"+descriptor.getFd())){reopen=probe.read()==71;}catch(IOException ignored){}
        android.util.Log.i("MoE4All","SAF descriptor header valid; procfs reopen="+reopen);
      }
      source.put("fd",descriptor.getFd());source.remove("uri");
  }
  @Override protected void onSaveInstanceState(Bundle out){
    out.putString("model_selection_callback",modelSelectionCallback);
    out.putString("export_selection_callback",exportSelectionCallback);
    out.putString("selection_key",selectionKey);out.putString("directory_callback",directoryCallback);out.putString("directory_key",directoryKey);
    super.onSaveInstanceState(out);
  }
  @Override protected void onResume(){super.onResume();publishSavedModel();}
  @Override protected void onActivityResult(int request,int code,Intent data){
    super.onActivityResult(request,code,data);
      if(request==PICK_WEB_FILE){ValueCallback<Uri[]> callback=webFileCallback;webFileCallback=null;if(callback!=null)callback.onReceiveValue(WebChromeClient.FileChooserParams.parseResult(code,data));return;}
      if(request==EXPORT_CONFIG){final String callback=configExportCallback,text=configExportText;configExportCallback=null;configExportText=null;if(code!=RESULT_OK||data==null||data.getData()==null){reply(callback,false,null);return;}final Uri target=data.getData();workers.execute(()->{try(OutputStream out=getContentResolver().openOutputStream(target,"w")){if(out==null||text==null)throw new IOException("Configuration save was interrupted; retry");out.write(text.getBytes(StandardCharsets.UTF_8));reply(callback,true,null);}catch(Exception error){reply(callback,null,error);}});return;}
    if(request==PICK_DIRECTORY){
      final String callback=directoryCallback,key=directoryKey;directoryCallback=null;
      if(code!=RESULT_OK||data==null||data.getData()==null){reply(callback,JSONObject.NULL,null);return;}
      final Uri tree=data.getData();
      try{getContentResolver().takePersistableUriPermission(tree,data.getFlags()&(Intent.FLAG_GRANT_READ_URI_PERMISSION|Intent.FLAG_GRANT_WRITE_URI_PERMISSION));}catch(SecurityException ignored){}
      workers.execute(()->{try{String value="speech_lexicon".equals(key)?ModuleAssets.importSpeechAssets(this,tree).toURI().toString():tree.toString();reply(callback,new JSONObject().put("path",value),null);}catch(Exception error){reply(callback,null,error);}});return;
    }
    if(request!=PICK_MODEL&&request!=EXPORT_MODEL)return;
    final String resultKey=selectionKey;
    String callback=request==PICK_MODEL?modelSelectionCallback:exportSelectionCallback;
    if(request==PICK_MODEL)modelSelectionCallback=null;else exportSelectionCallback=null;
    if(code!=RESULT_OK){reply(callback,JSONObject.NULL,null);return;}
    final java.util.ArrayList<Uri> uris;
    try{
      uris=resultUris(data);
      if(uris.isEmpty())throw new Exception("未收到文件，请重新选择 / No file returned; select it again");
      if(request==EXPORT_MODEL&&uris.size()!=1)throw new Exception("请选择一个保存位置 / Choose one save location");
    }catch(Exception error){if(request==PICK_MODEL)selectionFailed(callback,error);else reply(callback,null,error);return;}
    if(request==PICK_MODEL){
      for(Uri uri:uris)try{getContentResolver().takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION);}catch(SecurityException ignored){}
      if(uris.size()>1){
        new AlertDialog.Builder(this).setTitle("导入分片模型 / Import shards").setMessage("将所选分片复制到 APP 模型目录，原文件保留。 / Copy the selected shards into app storage; originals are retained.").setPositiveButton("导入 / Import",(d,w)->workers.execute(()->{
          try{completeModelSelection(callback,importShards(uris),resultKey);}catch(Exception error){selectionFailed(callback,error);}
        })).setNegativeButton("取消 / Cancel",(d,w)->reply(callback,JSONObject.NULL,null)).setOnCancelListener(d->reply(callback,JSONObject.NULL,null)).show();
        return;
      }
    }
    workers.execute(()->{
      try{
        if(request==PICK_MODEL)completeModelSelection(callback,selected(uris.get(0)),resultKey);
        else{downloads.export(uris.get(0));reply(callback,true,null);}
      }catch(Exception error){if(request==PICK_MODEL)selectionFailed(callback,error);else reply(callback,null,error);}
    });
  }
  JSONObject importShards(java.util.List<Uri> selected)throws Exception{
    if(selected.size()>256)throw new Exception("Too many shards");
    File directory=new File(getExternalFilesDir("models"),"import-"+java.util.UUID.randomUUID());
    if(!directory.mkdirs())throw new Exception("Cannot create import directory");
    boolean complete=false;
    try{
    long total=0;
    java.util.HashSet<String> names=new java.util.HashSet<>();
    for(int i=0;i<selected.size();i++){
      Uri uri=selected.get(i);
      String name=displayName(uri);
      if(!name.matches("[A-Za-z0-9._+-]{1,200}\\.gguf")||!names.add(name))throw new Exception("Invalid or duplicate shard filename");
      try(ParcelFileDescriptor fd=getContentResolver().openFileDescriptor(uri,"r")){
        long size=fd.getStatSize();
        if(size>0)total+=size;
      }
    }
    if(total>directory.getUsableSpace()-128L*1024*1024)throw new Exception("Not enough storage for all shards");
    File first=null;
    for(int i=0;i<selected.size();i++){
      Uri uri=selected.get(i);
      File target=new File(directory,displayName(uri));
      try(InputStream in=getContentResolver().openInputStream(uri);OutputStream out=new FileOutputStream(target)){
        byte[] buffer=new byte[256*1024];
        int n;
        while((n=in.read(buffer))!=-1)out.write(buffer,0,n);
      }
      if(first==null||target.getName().compareTo(first.getName())<0)first=target;
      emit("notice","Import "+(i+1)+" / "+selected.size());
    }
    JSONObject model=selected(Uri.fromFile(first));
    complete=true;return model;
    }finally{if(!complete){File[] copies=directory.listFiles();if(copies!=null)for(File copy:copies)if(copy.isFile())copy.delete();directory.delete();}}
  }
  @Override public void onConfigurationChanged(Configuration config){
    super.onConfigurationChanged(config);
      applySystemTheme();
    emit("theme",(config.uiMode&Configuration.UI_MODE_NIGHT_MASK)==Configuration.UI_MODE_NIGHT_YES?"dark":"light");
  }
    void applySystemTheme(){
      boolean dark=(getResources().getConfiguration().uiMode&Configuration.UI_MODE_NIGHT_MASK)==Configuration.UI_MODE_NIGHT_YES;
      int color=dark?0xff1e201e:0xfff5f6f3;
      getWindow().setStatusBarColor(color);getWindow().setNavigationBarColor(color);
      if(Build.VERSION.SDK_INT>=30){android.view.WindowInsetsController controller=getWindow().getDecorView().getWindowInsetsController();if(controller!=null)controller.setSystemBarsAppearance(dark?0:android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS|android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS,android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS|android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS);}
      else getWindow().getDecorView().setSystemUiVisibility(dark?0:android.view.View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR|android.view.View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
    }
  @Override public void onBackPressed(){
      if(keyboardVisible){((android.view.inputmethod.InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(web.getWindowToken(),0);return;}
      if(pageReady){web.evaluateJavascript("Boolean(window.EngineUi&&window.EngineUi.back&&window.EngineUi.back())",handled->{if(!"true".equals(handled))showExit();});return;}
      showExit();
    }
    void showExit(){
    new AlertDialog.Builder(this).setTitle("离开 MoE4All？ / Leave MoE4All?").setMessage("可以保留后台运行，或停止引擎并退出。 / Keep running in the background or stop the engine.").setPositiveButton("后台运行 / Background",(d,w)->finish()).setNeutralButton("停止并退出 / Stop & exit",(d,w)->{
      startService(new Intent(this,EngineService.class).setAction("stop"));finish();
    }).setNegativeButton("取消 / Cancel",null).show();
  }
  @Override protected void onDestroy(){
    alive=false;
    if(prefs!=null&&selectionListener!=null)prefs.unregisterOnSharedPreferenceChangeListener(selectionListener);
    if(reports!=null)reports.close();
    if(webFileCallback!=null){webFileCallback.onReceiveValue(null);webFileCallback=null;}
    if(web!=null){
      web.removeJavascriptInterface("Android");
      web.destroy();
    }
    workers.shutdown();
    super.onDestroy();
  }
}
