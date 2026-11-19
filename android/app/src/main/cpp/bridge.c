#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include "moe4all_android.h"
JNIEXPORT jbyteArray JNICALL Java_com_moe4all_engine_NativeBridge_call(JNIEnv *env,jclass cls,jbyteArray request){
 (void)cls; jsize size=(*env)->GetArrayLength(env,request);if(size<=0||size>512*1024)return NULL;
 jbyte *bytes=(*env)->GetByteArrayElements(env,request,NULL);if(!bytes)return NULL;
 M4aAndroidBuffer result={0};m4a_android_call((const uint8_t*)bytes,(size_t)size,&result);
 (*env)->ReleaseByteArrayElements(env,request,bytes,JNI_ABORT);
 jbyteArray out=NULL;if(result.data&&result.len<=16*1024*1024){out=(*env)->NewByteArray(env,(jsize)result.len);if(out)(*env)->SetByteArrayRegion(env,out,0,(jsize)result.len,(const jbyte*)result.data);}
 m4a_android_buffer_release(&result);return out;
}
