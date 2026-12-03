/* 
* Project : iZ3D Stereo Driver
* Copyright (C) iZ3D Inc. 2002 - 2010
*/

#pragma once

#include "..\CommonUtils\System.h"
//#include "BaseSwapChain.h"

//--- keyboard settings ---
#define KEYBOARD_SCAN_RATE  100
#define REPEAT_ACCELERATION 1.01f   // Acceleration factor for speed multiplication

class KeyboardHook
{
public:
	KeyboardHook(); 
	~KeyboardHook();
	void S3DAPI_API initialize(DataInput* input);
	void S3DAPI_API setBackBufferWidth(DWORD width);
	//void setSwapChain(CBaseSwapChain* pSwapChain)	{ m_pSwapChain = pSwapChain; }
	void S3DAPI_API clear();
	// A screenshot key press since the last call; this thread is the key's only poller, so a tap is not lost to it.
	bool S3DAPI_API TakeScreenshotRequest();
#pragma warning(disable:4251)
	CriticalSection m_Access;
#pragma warning(default:4251)
private:
	bool canRun() { return WaitForSingleObject(m_hThreadStopEvent, 1000/KEYBOARD_SCAN_RATE) != WAIT_OBJECT_0; }
	void KeyboardProcedure();
	bool IsKeyWorkInMono(EventId id);

	HANDLE		m_hHotKeyThread;
	unsigned    m_HotKeyThreadId;
	DWORD       m_FirstTimeKeyPressed;
	DWORD       m_LastKeyCodePressed;
	DWORD       m_RepeatCount;
	float       m_rBackBufferWidth;
	float       m_Scale;
	//CBaseSwapChain*	 m_pSwapChain;		
	HANDLE		m_hThreadStopEvent;
	//BOOL		m_RepaintNextFrame;
	//LARGE_INTEGER m_LastUpdateTime;
	long volatile	m_rc;
	long volatile	m_ScreenshotRequest;
	static DWORD m_KeyRepeatRate;
	static DWORD m_KeyRepeatDelay;

	friend DWORD WINAPI HotKeyThread(KeyboardHook* lpParameter);
};

extern S3DAPI_API KeyboardHook gKbdHook;

// 0.4.4: resolve a HotKeyList event to the user's current binding, formatted
// for display. Reads `gInfo.HotKeyList[]` so the string reflects any Config
// .xml <Keys> override. Encoding is (modifier<<8 | VK), modifier bits:
//   0x1 = Shift, 0x2 = Ctrl, 0x4 = Alt, 0x8 = Win  (pre-shift)
// Example outputs: "Num *", "Ctrl + Num 0", "Alt + Num +", "F1", "[", "<unbound>".
// Returns false when the event has no entry or code == 0.
bool S3DAPI_API FormatHotKey(EventId e, char* out, size_t cap);