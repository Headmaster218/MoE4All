package com.moe4all.engine;
import android.net.Uri;
import android.provider.DocumentsContract;
import java.io.*;
import org.json.*;

/** Only the small CPU speech dictionaries are imported; GGUF weights stay behind retained FDs. */
final class ModuleAssets {
  static File importSpeechAssets(MainActivity activity,Uri tree)throws Exception{
    File root=new File(activity.getFilesDir(),"speech-assets"),folder=new File(root,java.util.UUID.randomUUID().toString());
    if(!folder.mkdirs())throw new IOException("Cannot create speech asset directory");
    boolean complete=false;long total=0;
    java.util.HashMap<String,Uri> files=new java.util.HashMap<>();
    try{
      Uri children=DocumentsContract.buildChildDocumentsUriUsingTree(tree,DocumentsContract.getTreeDocumentId(tree));
      try(android.database.Cursor cursor=activity.getContentResolver().query(children,new String[]{DocumentsContract.Document.COLUMN_DOCUMENT_ID,DocumentsContract.Document.COLUMN_DISPLAY_NAME},null,null,null)){
        if(cursor==null)throw new IOException("Cannot read the selected directory");
        while(cursor.moveToNext()){
          String name=cursor.getString(1);
          if(java.util.Arrays.asList("lexicon.txt","tokens.txt","config.json").contains(name))files.put(name,DocumentsContract.buildDocumentUriUsingTree(tree,cursor.getString(0)));
        }
      }
      for(String name:new String[]{"lexicon.txt","tokens.txt","config.json"}){
        Uri file=files.get(name);if(file==null)throw new IOException("资源目录缺少 / Missing "+name);
        try(InputStream in=activity.getContentResolver().openInputStream(file);OutputStream out=new FileOutputStream(new File(folder,name))){
          if(in==null)throw new IOException("Cannot read "+name);byte[] buffer=new byte[64*1024];int count;
          while((count=in.read(buffer))!=-1){total+=count;if(total>32L*1024*1024)throw new IOException("Speech dictionaries exceed 32 MiB");out.write(buffer,0,count);}
        }
      }
      complete=true;return folder;
    }finally{if(!complete){File[] partial=folder.listFiles();if(partial!=null)for(File file:partial)if(file.isFile())file.delete();folder.delete();}}
  }
}
