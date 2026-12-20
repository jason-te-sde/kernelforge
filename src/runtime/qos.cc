#include "runtime/qos.h"

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace kf {

void set_current_thread_interactive() {
#ifdef __APPLE__
  // The result is advisory: a failure leaves the thread at its default class, which only makes
  // timings slower, never wrong.
  (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

}  // namespace kf
