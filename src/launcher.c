// NovaASR 1.5 Windows file picker. Keep all user paths out of the command shell.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <stdio.h>
#include <wchar.h>
static const wchar_t *title=L"NovaASR 1.5  |  Leaderboard Edition";
static wchar_t file[8192],folder[8192],exe[8256],model[8256],out[8300],cmd[32768],message[8600];
static int problem(const wchar_t *s){MessageBoxW(NULL,s,title,MB_ICONERROR);return 1;}
int WINAPI wWinMain(HINSTANCE app,HINSTANCE prev,PWSTR raw,int show){
 DWORD len=GetModuleFileNameW(NULL,folder,8192);
 if(!len||len>=8192)return problem(L"Extract all files to a shorter folder.");
 wchar_t *slash=wcsrchr(folder,L'\\');if(!slash)return 1;slash[1]=0;
 int argc=0;wchar_t **argv=CommandLineToArgvW(GetCommandLineW(),&argc);
 if(argc==2&&wcslen(argv[1])<8191){wcscpy(file,argv[1]);}
 else {
  OPENFILENAMEW pick={0};pick.lStructSize=sizeof pick;pick.lpstrTitle=L"Choose English audio";
  pick.lpstrFile=file;pick.nMaxFile=8192;pick.lpstrFilter=L"MP3 or 16 kHz mono PCM16 WAV\0*.mp3;*.wav\0\0";
  pick.Flags=OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR;
  if(!GetOpenFileNameW(&pick))return 0;
 }
 if(argv)LocalFree(argv);
 if(wcschr(file,L'"')||!wcschr(file,L'\\'))return problem(L"Please select an absolute file path.");
 int opt=MessageBoxW(NULL,L"Use NVIDIA CUDA?\n\nYes   ·   RTX 4060 or H200 (experimental)\nNo    ·   CPU (recommended first run)\n\nA new TXT file will be saved beside the audio.",title,MB_YESNOCANCEL|MB_DEFBUTTON2|MB_ICONQUESTION);
 if(opt!=IDYES&&opt!=IDNO)return 0;
 swprintf(exe,8256,L"%lsnovaasr%ls.exe",folder,opt==IDYES?L"-cuda":L"");
 swprintf(model,8256,L"%lsnovaasr-q8.bin",folder);
 if(GetFileAttributesW(model)==INVALID_FILE_ATTRIBUTES||GetFileAttributesW(exe)==INVALID_FILE_ATTRIBUTES)
  return problem(L"Extract the full ZIP. Keep the model and both workers beside the launcher.");
 SECURITY_ATTRIBUTES sa={sizeof sa,NULL,TRUE};
 HANDLE output=INVALID_HANDLE_VALUE;
 for(int i=1;i<=999;i++){
  swprintf(out,8300,L"%ls.NovaASR-%03d.txt",file,i);
  output=CreateFileW(out,GENERIC_WRITE,0,&sa,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,NULL);
  if(output!=INVALID_HANDLE_VALUE||GetLastError()!=ERROR_FILE_EXISTS)break;
 }
 if(output==INVALID_HANDLE_VALUE)return problem(L"Cannot create a new TXT. Move the audio to a writable folder.");
 HANDLE nul=CreateFileW(L"NUL",GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,0,NULL);
 STARTUPINFOW si={0};si.cb=sizeof si;si.dwFlags=STARTF_USESTDHANDLES;
 si.hStdOutput=output;si.hStdError=si.hStdInput=nul;
 PROCESS_INFORMATION pi={0};
 swprintf(cmd,32768,L"\"%ls\" \"%ls\" \"%ls\"",exe,model,file);
 DWORD status=1;ULONGLONG t=GetTickCount64();
 BOOL ok=CreateProcessW(exe,cmd,NULL,NULL,TRUE,CREATE_NO_WINDOW,NULL,folder,&si,&pi);
 if(ok){
  HWND win=CreateWindowExW(WS_EX_DLGMODALFRAME,L"STATIC",L"\r\nTranscribing locally with NovaASR 1.5…\r\nPlease wait.",WS_POPUP|WS_VISIBLE|WS_BORDER|SS_CENTER,
   (GetSystemMetrics(SM_CXSCREEN)-400)/2,(GetSystemMetrics(SM_CYSCREEN)-110)/2,400,110,NULL,NULL,app,NULL);
  MSG msg;
  while(WaitForSingleObject(pi.hProcess,80)==WAIT_TIMEOUT)while(PeekMessageW(&msg,NULL,0,0,PM_REMOVE)){TranslateMessage(&msg);DispatchMessageW(&msg);}
  if(win)DestroyWindow(win);
  GetExitCodeProcess(pi.hProcess,&status);CloseHandle(pi.hThread);CloseHandle(pi.hProcess);
 }
 ULONGLONG ms=GetTickCount64()-t;
 CloseHandle(output);CloseHandle(nul);
 if(status!=0){DeleteFileW(out);return problem(L"Transcription failed. Check the audio format. For CUDA, check the GPU driver or select CPU. The console worker prints error details.");}
 swprintf(message,8600,L"Saved on %ls in %.3f seconds including model load.\n\n%ls\n\nOpen the transcript?",opt==IDYES?L"CUDA":L"CPU",ms/1000.,out);
 if(MessageBoxW(NULL,message,title,MB_YESNO|MB_ICONINFORMATION)==IDYES)ShellExecuteW(NULL,L"open",out,NULL,NULL,SW_SHOWNORMAL);
 return 0;
}
