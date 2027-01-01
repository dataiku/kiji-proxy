package server

import (
	"os"
	"os/signal"
	"syscall"
	"testing"
	"time"
)

// A closing terminal window sends SIGHUP. Without a handler Kiji would die
// before it switches the system proxy off. nohup has to keep working, though.
func TestNotifyStopOnHangup(t *testing.T) {
	stop := make(chan os.Signal, 1)
	defer signal.Reset(syscall.SIGHUP)
	defer signal.Stop(stop)

	// nohup starts a process with SIGHUP ignored.
	signal.Ignore(syscall.SIGHUP)
	notifyStop(stop)
	if !signal.Ignored(syscall.SIGHUP) {
		t.Error("a closing terminal would stop Kiji despite nohup")
	}

	// The second channel keeps SIGHUP from killing the test if stop misses it.
	signal.Reset(syscall.SIGHUP)
	received := make(chan os.Signal, 1)
	signal.Notify(received, syscall.SIGHUP)
	defer signal.Stop(received)
	notifyStop(stop)
	if err := syscall.Kill(os.Getpid(), syscall.SIGHUP); err != nil {
		t.Fatal(err)
	}
	<-received
	select {
	case <-stop:
	case <-time.After(time.Second):
		t.Error("a closing terminal doesn't stop Kiji")
	}
}
