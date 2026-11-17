#define _GNU_SOURCE
#include <signal.h>
#include <sys/time.h>
#include <ucontext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <execinfo.h>
#define MAXS 400000
#define D 12
static void* buf[MAXS][D]; static int nd[MAXS]; static volatile long n=0;
extern char* program_invocation_short_name; static int on=0;
static void h(int sig, siginfo_t* si, void* uc){ long k=__sync_fetch_and_add(&n,1); if(k>=MAXS) return;
  void* tmp[D+3]; int m=backtrace(tmp,D+3); /* frames: h, sigreturn, then interrupted */
  buf[k][0]=(void*)((ucontext_t*)uc)->uc_mcontext.gregs[REG_RIP]; int j=1;
  for(int i=3;i<m && j<D;i++) buf[k][j++]=tmp[i]; nd[k]=j; }
__attribute__((constructor)) static void start(void){
  const char* want=getenv("SAMPLER_EXE"); if(!want||strcmp(want,program_invocation_short_name)) return; on=1;
  void* t[4]; backtrace(t,4);
  struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_sigaction=h; sa.sa_flags=SA_SIGINFO|SA_RESTART; sigaction(SIGPROF,&sa,0);
  struct itimerval it={{0,1000},{0,1000}}; setitimer(ITIMER_PROF,&it,0);
}
__attribute__((destructor)) static void stop(void){ if(!on) return;
  struct itimerval it={{0,0},{0,0}}; setitimer(ITIMER_PROF,&it,0);
  const char* out=getenv("SAMPLER_OUT"); if(!out) out="samples";
  char p[512]; snprintf(p,sizeof p,"%s.maps",out);
  FILE* m=fopen("/proc/self/maps","r"); FILE* o=fopen(p,"w"); char l[1024]; while(fgets(l,sizeof l,m)) fputs(l,o); fclose(m); fclose(o);
  FILE* f=fopen(out,"w"); long N=n<MAXS?n:MAXS; for(long i=0;i<N;i++){ for(int j=0;j<nd[i];j++) fprintf(f,"%p ",buf[i][j]); fprintf(f,"\n");} fclose(f);
}
