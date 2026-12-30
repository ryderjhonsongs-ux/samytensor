#ifndef ST_HILOS_H
#define ST_HILOS_H
/* Reparte el rango [0, n) en trozos entre varios hilos. fn debe ser segura:
 * cada trozo escribe solo en su propia parte. */
typedef void (*st_tarea_fn)(void *arg, int desde, int hasta);
void st_paralelo(int n, int trozo, st_tarea_fn fn, void *arg);
void st_set_hilos(int n);
int  st_get_hilos(void);
#endif
