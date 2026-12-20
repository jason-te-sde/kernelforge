#ifndef KF_RUNTIME_QOS_H
#define KF_RUNTIME_QOS_H

namespace kf {

// Asks the OS to schedule the calling thread at the highest interactive priority. On macOS this
// is pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0), which keeps the thread on the
// performance cores; on Linux it does nothing.
void set_current_thread_interactive();

}  // namespace kf

#endif  // KF_RUNTIME_QOS_H
