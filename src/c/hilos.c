/* Grupo fijo de hilos. Los trozos se reparten a demanda, para que los nucleos
 * lentos (big.LITTLE) no frenen a los rapidos. */
#include "hilos.h"
#include <stdlib.h>

#ifdef _WIN32
void st_paralelo(int n, int trozo, st_tarea_fn fn, void *arg) { (void)trozo; if (n > 0) fn(arg, 0, n); }
void st_set_hilos(int n) { (void)n; }
int  st_get_hilos(void) { return 1; }
#else
#include <pthread.h>
#include <unistd.h>

enum { MAX_HILOS = 16 };

static pthread_mutex_t uso = PTHREAD_MUTEX_INITIALIZER;    /* un trabajo a la vez */
static pthread_mutex_t mx = PTHREAD_MUTEX_INITIALIZER;     /* protege lo de abajo */
static pthread_cond_t hay = PTHREAD_COND_INITIALIZER;
static pthread_cond_t listo = PTHREAD_COND_INITIALIZER;
static int deseados = 0, creados = 0, atfork_puesto = 0;
static st_tarea_fn tarea;
static void *tarea_arg;
static int total, paso, siguiente, activos, permitidos;

static int por_defecto(void) {
    const char *e = getenv("SAMYTENSOR_HILOS");
    long n = e ? strtol(e, NULL, 10) : 0;
    if (n <= 0) {
        n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n > 4) n = 4;
    }
    if (n < 1) n = 1;
    return n > MAX_HILOS ? MAX_HILOS : (int)n;
}

int st_get_hilos(void) {
    pthread_mutex_lock(&mx);
    if (!deseados) deseados = por_defecto();
    int n = deseados;
    pthread_mutex_unlock(&mx);
    return n;
}

void st_set_hilos(int n) {
    pthread_mutex_lock(&mx);
    deseados = n < 1 ? 1 : (n > MAX_HILOS ? MAX_HILOS : n);
    pthread_mutex_unlock(&mx);
}

/* Se llama con mx tomado */
static void trabajar(void) {
    while (siguiente < total) {
        int a = siguiente, b = total - a > paso ? a + paso : total;
        siguiente = b;
        st_tarea_fn f = tarea;
        void *x = tarea_arg;
        pthread_mutex_unlock(&mx);
        f(x, a, b);
        pthread_mutex_lock(&mx);
    }
}

static void *obrero(void *p) {
    (void)p;
    pthread_mutex_lock(&mx);
    for (;;) {
        while (siguiente >= total || permitidos <= 0) pthread_cond_wait(&hay, &mx);
        permitidos--;
        activos++;
        trabajar();
        if (--activos == 0) pthread_cond_signal(&listo);
    }
    return NULL;
}

/* Tras fork() el hijo no hereda los hilos: se empieza de cero */
static void en_el_hijo(void) {
    pthread_mutex_init(&uso, NULL);
    pthread_mutex_init(&mx, NULL);
    pthread_cond_init(&hay, NULL);
    pthread_cond_init(&listo, NULL);
    creados = total = siguiente = activos = permitidos = 0;
}

void st_paralelo(int n, int trozo, st_tarea_fn fn, void *arg) {
    if (n <= 0) return;
    if (trozo < 1) trozo = 1;
    int hilos = st_get_hilos();
    /* Si otro hilo de Python ya esta usando el grupo, se hace en serie */
    if (hilos < 2 || n <= trozo || pthread_mutex_trylock(&uso) != 0) {
        fn(arg, 0, n);
        return;
    }
    pthread_mutex_lock(&mx);
    if (!atfork_puesto) { pthread_atfork(NULL, NULL, en_el_hijo); atfork_puesto = 1; }
    while (creados < hilos - 1) {
        pthread_t t;
        if (pthread_create(&t, NULL, obrero, NULL) != 0) break;
        pthread_detach(t);
        creados++;
    }
    tarea = fn;
    tarea_arg = arg;
    total = n;
    paso = trozo;
    siguiente = 0;
    permitidos = hilos - 1;
    pthread_cond_broadcast(&hay);
    trabajar();                      /* el hilo que llama tambien trabaja */
    while (activos > 0) pthread_cond_wait(&listo, &mx);
    permitidos = 0;
    pthread_mutex_unlock(&mx);
    pthread_mutex_unlock(&uso);
}
#endif
