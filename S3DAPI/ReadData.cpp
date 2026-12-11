/* IZ3D_FILE: $Id$ 
*
* Project : iZ3D Stereo Driver
* Copyright (C) iZ3D Inc. 2002 - 2010
*
* $Author$
* $Revision$
* $Date$
* $LastChangedBy$
* $URL$
*/
#include "StdAfx.h"
#include "ReadData.h"
#include "VulkanImplicitLayer.h"        // EnsureVulkanImplicitLayerRegistered
#include <Shlobj.h>
#include <Shlwapi.h>
#include <float.h>
#include "ShaderProfileData.h"
#include "UniversalMono.h"              // ApplyUniversalMonoDefaults()
#include "../../CommonUtils/StringUtils.h"
#include "../../CommonUtils/CommonResourceFolders.h"
#include "..\Shared\OutputModeNames.h"  // ResolveOutputModeName + OutputModeToLegacyDll

char* LOCALIZATION_TEXT_LIST[] =
{
	"CountingFPS",
	"Mono",
	"Stereo",
	"drop",
	"Preset",
	"Convergence",
	"ConvergenceINF",
	"Separation",
	"AutoFocus",
	"ON",
	"OFF",
	"tooMuchSeparation",
	"SwapLR",
	"DaysLeft",
	"CantFindStereoDevice",
	"CantLoadOutputDLL",
	"UpdateAMDDriver",
	"NotSupported3DDevice",
};

C_ASSERT(_countof(LOCALIZATION_TEXT_LIST) == LT_TotalStrings);

TiXmlDocument *g_docSystemProfiles = NULL;
TiXmlNode* g_nodeSystemProfile = NULL;
TiXmlDocument *g_docCommunityProfiles = NULL;
TiXmlNode* g_nodeCommunityProfile = NULL;
TiXmlDocument *g_docUserProfiles = NULL;
TiXmlNode* g_nodeUserProfile = NULL;
TiXmlDocument *g_docConfig = NULL;
TiXmlNode* g_outputConfig = NULL;
int g_PreTransformProjectionId = 0;

// QueryBoolAsInt is a helper function that reads an integer attribute from an
// XML element and converts it to a boolean value. This was previously using
// QueryBoolAttribute, but that function is not available in the ticpp version
// we are using, so this is a helper to avoid needing the a different version
// of TinyXML.
static int QueryBoolAsInt(TiXmlElement* elem, const char* name, bool* bval)
{
	int ival;
	int result = elem->QueryIntAttribute(name, &ival);
	if (result == TIXML_SUCCESS)
		*bval = (ival != 0);
	return result;
}

// Backing store for GetOutputConfigXml()'s returned pointer.
static std::string g_outputConfigXml;

// Serialise the active output method's config subtree (g_outputConfig) to
// a string so callers on the other side of the S3DAPI DLL boundary can
// re-parse it with their own TinyXML/ticpp. S3DAPI links plain TinyXML
// 2.6.2; S3DWrapper*/OutputMethod DLLs link the ticpp shim, which has a
// different vtable/sizeof layout. Walking an S3DAPI-allocated node from
// a shim-built DLL reads garbage offsets and crashes (observed as a GPF
// in AnaglyphOutput on Batman: Arkham Asylum).
S3DAPI_API const char* GetOutputConfigXml()
{
	if (!g_outputConfig)
		return NULL;
	TiXmlPrinter printer;
	printer.SetStreamPrinting();  // compact; whitespace is irrelevant to re-parse
	g_outputConfig->Accept(&printer);
	g_outputConfigXml = printer.CStr();
	return g_outputConfigXml.c_str();
}

enum ValueType
{
	vtInt,
	vtBool,
	vtFloat,
	vtString
};

struct XmlValue
{
	char*		pName;
	void*		pVal;
	ValueType	Type;

	void ReadData(TiXmlElement* pElem, char* pAttribute = "Value");
};

void XmlValue::ReadData(TiXmlElement* pElem, char* pAttribute)
{
	const CHAR* VendorC = pElem->Attribute("Vendor");
	std::wstring Vendor;
	if (VendorC)
		Vendor = common::utils::to_unicode_simple(pElem->Attribute("Vendor"));
	if (Vendor.empty() || _tcscmp( Vendor.c_str(), gInfo.Vendor ) == 0 )
	{
		switch(Type)
		{
		case vtInt:
			pElem->QueryIntAttribute("Value", (int*)pVal);
			break;
		case vtBool:
			QueryBoolAsInt(pElem, "Value", (bool*)pVal);
			break;
		case vtFloat:
			pElem->QueryFloatAttribute("Value", (float*)pVal);
			break;
		case vtString:
			{
				// Attribute() returns NULL when the attribute is absent; feeding
				// that straight into to_unicode_simple constructs std::string(NULL)
				// (UB / crash). Leave pVal untouched (keeps its default) if missing.
				const CHAR* attr = pElem->Attribute(pAttribute);
				if (attr)
					_tcscpy((TCHAR*)pVal,
						common::utils::to_unicode_simple(attr).c_str());
			}
			break;
		}
	}
}

#define DECLARE_IVALUE(Value) { #Value, (void *)&gInfo.Value, vtInt }
#define DECLARE_BVALUE(Value) { #Value, (void *)&gInfo.Value, vtBool }
#define DECLARE_FVALUE(Value) { #Value, (void *)&gInfo.Value, vtFloat }
#define DECLARE_SVALUE(Value) { #Value, (void *)&gInfo.Value, vtString }

// The <Engine Name> block a <Profile> names with <Engine Value/>: read before the profile, so the profile's own values win.
static TiXmlNode* EngineNode( TiXmlNode* profile )
{
	if (!profile || strcmp(profile->Value(), "Profile") != 0 || !profile->Parent())
		return NULL;
	TiXmlElement* use = profile->FirstChildElement("Engine");
	const char* name = use ? use->Attribute("Value") : NULL;
	if (!name)
		return NULL;
	for( TiXmlElement* engine = profile->Parent()->FirstChildElement("Engine"); engine; engine = engine->NextSiblingElement("Engine") )
	{
		const char* engineName = engine->Attribute("Name");
		if (engineName && strcmp(engineName, name) == 0)
			return engine;
	}
	return NULL;
}

void ReadProfilePart1Data( TiXmlNode* node, bool print = true )
{
	if (node)
	{
		if (TiXmlNode* engine = EngineNode(node))
			ReadProfilePart1Data(engine, print);
#ifndef FINAL_RELEASE
		if (print)
		{
			TiXmlPrinter printer;
			TiXmlElement* itemElement = node->ToElement();
			//const std::string* Name = itemElement->Attribute(std::string("Name"));
			node->Accept(&printer);
			DEBUG_MESSAGE(_T("%s"), common::utils::to_unicode_simple(printer.CStr()).c_str() );
		}
#endif
		XmlValue pValItems[] =
		{
			DECLARE_IVALUE(RouterType),
			DECLARE_BVALUE(EnableStereo),
			DECLARE_BVALUE(DisableD3D10Driver),
			DECLARE_BVALUE(AlternativeSetFullscreenStateOrder),
			// 0.5.1 Vulkan implicit-layer auto-registration (opt-in).
			DECLARE_BVALUE(EnableAutoImplicitLayer),
		};

		for( TiXmlElement* itemElement = node->FirstChildElement(); itemElement; itemElement = itemElement->NextSiblingElement() )
		{
			int i;
			bool ValueFound = false;
			for (i = 0; i < _countof(pValItems); i++)
			{
				if ( strcmp( itemElement->Value(), pValItems[i].pName ) == 0 )
				{
					ValueFound = true;
					break;
				}
			}
			if (ValueFound)
			{
				pValItems[i].ReadData(itemElement);
			}
		}
	}
}


bool ReadConfigRouterType()
{
	TCHAR szApplicationFileName[MAX_PATH];
	_tcscpy_s<MAX_PATH>(szApplicationFileName, gInfo.ApplicationFileName);
	_tcslwr_s<MAX_PATH>(szApplicationFileName);
	TCHAR szConfigFileName[MAX_PATH];
	GetConfigFullPath(szConfigFileName);
	g_docConfig = DNew TiXmlDocument( common::utils::to_multibyte(szConfigFileName) );
	bool res = g_docConfig->LoadFile();
	if (!res)
	{
		DEBUG_MESSAGE(_T("File %s not found or corrupted\n"), szConfigFileName);
#ifdef FINAL_RELEASE
		// Last-ditch retry next to the driver DLLs: prefer wiz3D_Config.xml, then Config.xml.
		delete g_docConfig;
		_tprintf_s(szConfigFileName, MAX_PATH, "%s\\wiz3D_Config.xml", gInfo.DriverDirectory);
		g_docConfig = DNew TiXmlDocument( common::utils::to_multibyte(szConfigFileName));
		res = g_docConfig->LoadFile();
		if (!res)
		{
			delete g_docConfig;
			_tprintf_s(szConfigFileName, MAX_PATH, "%s\\Config.xml", gInfo.DriverDirectory);
			g_docConfig = DNew TiXmlDocument( common::utils::to_multibyte(szConfigFileName));
			res = g_docConfig->LoadFile();
		}
#endif
		if(!res)
		{
			DEBUG_MESSAGE(_T("File %s not found or corrupted\n"), szConfigFileName);
			delete g_docConfig;
			g_docConfig = NULL;
			gInfo.RouterType = ROUTER_TYPE_DISABLE_DRIVER; // disable driver if we can't read config
			return false;
		}
	}

	int nVersion = 0;
	TiXmlNode* rootNode = g_docConfig->FirstChild( "Config" );
	// LoadFile() only guarantees well-formed XML, not our schema: a valid file
	// whose root element is not <Config> (or an effectively empty document)
	// returns NULL here. Dereferencing it would crash the host game, so treat
	// a missing/non-element root the same as a corrupt config and bail.
	TiXmlElement* itemElement = rootNode ? rootNode->ToElement() : NULL;
	if (!itemElement)
	{
		DEBUG_MESSAGE(_T("Config.xml has no <Config> root element\n"));
		delete g_docConfig;
		g_docConfig = NULL;
		return false;
	}
	if (itemElement->QueryIntAttribute("Version", &nVersion) != TIXML_SUCCESS)
	{
		DEBUG_MESSAGE(_T("Error reading Version = %d; in Config.xml\n"), PROFILES_VERSION);
		delete g_docConfig;
		g_docConfig = NULL;
		return false;
	}
	if (PROFILES_VERSION < nVersion)
	{
		DEBUG_MESSAGE(_T("Unsupported Version = %d in Config.xml, required Version = %d\n"), 
			nVersion, PROFILES_VERSION);
		delete g_docConfig;
		g_docConfig = NULL;
		return false;
	}
	DEBUG_MESSAGE(_T("Config version: %d\n"), nVersion); 

	// GlobalSettings
	TiXmlNode* node = rootNode->FirstChild("GlobalSettings");
	if (node)
	{
		static XmlValue pValItems[] = 
		{
			// 0.4.1: these loaders used to be #ifndef FINAL_RELEASE but task #48
			// (surface CollectDebugInformation / DumpVS / DumpPS in shipped
			// Config.xml) wants them configurable in shipping builds too.
			DECLARE_BVALUE(ShowDebugInfo),
			DECLARE_BVALUE(DumpOn),
			DECLARE_BVALUE(DumpInitialData),
			DECLARE_BVALUE(DumpVS),
			DECLARE_BVALUE(DumpPS),
			DECLARE_BVALUE(DumpMeshes),
			DECLARE_BVALUE(DumpStereoImages),
			DECLARE_BVALUE(UseR32FDepthTextures),
			DECLARE_BVALUE(LockableDepthStencil),
			DECLARE_BVALUE(ClearBeforeEveryDrawWhenDoDump),
			DECLARE_BVALUE(ReplaceDSSurfacesByTextures),
			DECLARE_BVALUE(TwoPassRendering),
			DECLARE_SVALUE(OutputMethodDll),
			DECLARE_IVALUE(OutputMode),
			DECLARE_IVALUE(OutputSpanMode),
			DECLARE_IVALUE(DisplayScalingMode),
			DECLARE_IVALUE(DisplayNativeWidth),
			DECLARE_IVALUE(DisplayNativeHeight),
			DECLARE_IVALUE(ShutterMode),
			DECLARE_IVALUE(ShutterRefreshRate),
			DECLARE_BVALUE(ExtractDepthBuffer),
			DECLARE_BVALUE(DrawMonoImageOnSecondMonitor),
			DECLARE_BVALUE(UseMonoDeviceWrapper),
			DECLARE_BVALUE(UseCOMWrap),
			DECLARE_BVALUE(UseCOMWrapSwapChain),
			DECLARE_BVALUE(UseCOMWrapReplay),
			DECLARE_IVALUE(VerboseFrameTrace),
			DECLARE_IVALUE(FrameTraceStartFrame),
			DECLARE_FVALUE(COMWrapEyeShift),
			DECLARE_BVALUE(DuplicateDraws),
			DECLARE_BVALUE(CollectDebugInformation),
			DECLARE_IVALUE(ScreenshotType),
			DECLARE_BVALUE(FixVistaSP1ResetBug),
			DECLARE_BVALUE(DisableGammaApplying),
			DECLARE_SVALUE(Language),
		};

		for( itemElement = node->FirstChildElement(); itemElement; itemElement = itemElement->NextSiblingElement() )
		{
			int i;
			bool ValueFound = false;
			for (i = 0; i < _countof(pValItems); i++)
			{
				if ( strcmp( itemElement->Value(), pValItems[i].pName ) == 0 )
				{
					ValueFound = true;
					break;
				}
			}
			if (ValueFound)
			{
				pValItems[i].ReadData(itemElement);
			}
		}
	}

	// Resolve the configured OutputMethodDll + OutputMode through the
	// shared unified-naming table (Shared/OutputModeNames.h). After this
	// pass, gInfo.OutputMode carries the canonical numeric id and
	// gInfo.OutputMethodDll carries the legacy DLL name regardless of
	// whether the user wrote a canonical shortname ("Anaglyph"), a
	// legacy DLL name ("AnaglyphOutput"), or left the string empty and
	// set only a numeric OutputMode. Unknown or hardware-plugin names
	// (CMOShutter, Zalman, VR920, ...) pass through untouched so the
	// DX9 plugin loader still finds them. See the shared header's
	// comment block for the full priority rule.
	{
		// 0.4.1: OutputMode accepts a short name too (e.g. <OutputMode
		// Value="SRWeave"/>). The main parse pass runs QueryIntAttribute
		// which silently fails on a non-numeric Value and leaves the
		// gInfo field at zero; re-read the raw string here and resolve
		// through the names table. The OutputMethodDll resolver below
		// still wins if BOTH fields are set to recognised names, so
		// pre-0.4.1 configs keep their historical priority.
		if (TiXmlElement* omElement = node->FirstChildElement("OutputMode"))
		{
			const char* omRaw = omElement->Attribute("Value");
			if (omRaw && *omRaw)
			{
				int resolvedOM = wiz3d::ResolveOutputModeName(omRaw);
				if (resolvedOM != wiz3d::OUTMODE_UNKNOWN)
					gInfo.OutputMode = static_cast<DWORD>(resolvedOM);
			}
		}

		std::string nameAscii = common::utils::to_multibyte(gInfo.OutputMethodDll);
		int resolved = wiz3d::ResolveOutputModeName(nameAscii.c_str());
		if (resolved != wiz3d::OUTMODE_UNKNOWN)
		{
			gInfo.OutputMode = static_cast<DWORD>(resolved);
			const char* legacy = wiz3d::OutputModeToLegacyDll(resolved);
			if (legacy && *legacy)
			{
				WCHAR wlegacy[40] = {};
				MultiByteToWideChar(CP_UTF8, 0, legacy, -1, wlegacy, _countof(wlegacy));
				_tcscpy_s(gInfo.OutputMethodDll, _countof(gInfo.OutputMethodDll), wlegacy);
			}
		}
		else if (nameAscii.empty())
		{
			// No OutputMethodDll string set and the numeric OutputMode is
			// a known id -- backfill OutputMethodDll from the table so
			// DX9's plugin loader has something to look up.
			const char* legacy = wiz3d::OutputModeToLegacyDll(static_cast<int>(gInfo.OutputMode));
			if (legacy && *legacy)
			{
				WCHAR wlegacy[40] = {};
				MultiByteToWideChar(CP_UTF8, 0, legacy, -1, wlegacy, _countof(wlegacy));
				_tcscpy_s(gInfo.OutputMethodDll, _countof(gInfo.OutputMethodDll), wlegacy);
			}
		}
		// else: name was set but unrecognised (hardware plugin or user-
		// added custom plugin). Leave OutputMethodDll alone; the DX9
		// plugin loader will look up the file and either find it or log
		// a miss. gInfo.OutputMode keeps whatever numeric the config
		// specified (likely a plugin sub-mode selector).
	}

	// DefaultProfile
	node = rootNode->FirstChild("DefaultProfile");
	ReadProfilePart1Data(node, false);

	g_outputConfig = rootNode->FirstChild("Outputs");
	if (g_outputConfig)
	{
		std::string outputDll = common::utils::to_multibyte(gInfo.OutputMethodDll);
		g_outputConfig = g_outputConfig->FirstChild(outputDll.c_str());
	}

	return true;
}

// profileSource: 0=Base, 1=Community, 2=User. Used to set the right
// gInfo.bMatchedIn* flag when a real <File> match is found, so per-wrapper
// startup diagnostics can show which XML the active profile came from
// (and so authors of community / user profile fixes can confirm their
// XML is being picked up).
void ReadProfileRouterType(TCHAR* szApplicationFileName, TCHAR* szProfilesFileName, TiXmlDocument* &doc, TiXmlNode* &profileNode, bool bCreate, int profileSource = 0)
{
	std::string CharProfilesFileName = common::utils::to_multibyte(szProfilesFileName);
	doc = DNew TiXmlDocument( CharProfilesFileName.c_str() );
	if (!doc->LoadFile())
	{
		DEBUG_MESSAGE(_T("File %s not found or file corrupted\n"), szProfilesFileName);
		if (bCreate)
		{
			TiXmlDeclaration dec;
			dec.Parse( "<?xml version='1.0' encoding='UTF-8'?>", 0, TIXML_ENCODING_UNKNOWN );
			doc->InsertEndChild(dec);
			TiXmlElement node = TiXmlElement("Profiles");
			node.SetAttribute("Version", "1");
			doc->InsertEndChild(node);
			doc->SaveFile();
		} else
		{
			delete doc;
			doc = NULL;
		}
		return;
	}

	int nVersion = 0;
	BOOL bResult = 0;
	TiXmlNode* node = 0;
	TiXmlElement* itemElement = 0;
	node = doc->FirstChild( "Profiles" );
	if (!node)
	{
		// Malformed XML (no <Profiles> root) — bail out cleanly instead of NULL-deref.
		// Seen with CommunityProfile.xml whose outer comment was prematurely closed
		// by a nested <!-- ... --> block, which TinyXML parsed as broken structure.
		DEBUG_MESSAGE(_T("No <Profiles> root in %s\n"), szProfilesFileName);
		delete doc;
		doc = NULL;
		return;
	}
	itemElement = node->ToElement();
	if (itemElement->QueryIntAttribute("Version", &nVersion) != TIXML_SUCCESS)
	{
		DEBUG_MESSAGE(_T("Error reading Version = %d; in %s\n"), PROFILES_VERSION, szProfilesFileName);
		delete doc;
		doc = NULL;
		return;
	}
	if (PROFILES_VERSION < nVersion)
	{
		DEBUG_MESSAGE(_T("Unsupported Version = %d in %s, required Version = %d\n"), 
			nVersion, szProfilesFileName, PROFILES_VERSION);
		delete doc;
		doc = NULL;
		return;
	}
	DEBUG_MESSAGE(_T("Profile version: %d\n"), nVersion); 
	bool FileFound = false;
	bool bChangeProfileName;
	TCHAR* appFileName = PathFindFileName(szApplicationFileName);
	std::basic_string<TCHAR> AppCmdLine = gInfo.CmdLine;	
	std::transform(AppCmdLine.begin(), AppCmdLine.end(), AppCmdLine.begin(), tolower);	
	for( node = node->FirstChild("Profile"); node;	node = node->NextSibling("Profile") )
	{
		for( TiXmlElement* fileElem = node->FirstChildElement("File"); fileElem; fileElem = fileElem->NextSiblingElement("File") )
		{
			// A <File> with no Name attribute returns NULL here; from_utf8(NULL)
			// builds std::string(NULL) (UB). Skip nameless entries.
			const char* fileName = fileElem->Attribute("Name");
			if (!fileName)
				continue;
			std::basic_string<TCHAR> Name = common::utils::from_utf8(fileName);
			std::transform(Name.begin(), Name.end(), Name.begin(), tolower);
			if (_tcsicmp(appFileName, Name.c_str()) == 0)
			{
				if (!bCreate) // BaseProfile
					bChangeProfileName = true;
				else if (gInfo.ProfileName[0] == '\0')
					bChangeProfileName = true;
				else
				{
					int bUserChangeProfileName = 0;
					node->ToElement()->QueryIntAttribute("UserChangeProfileName", &bUserChangeProfileName);
					bChangeProfileName = bUserChangeProfileName != 0;
				}
				const char* cmdLine = fileElem->Attribute("CmdLine");
				if (cmdLine != NULL)
				{
					std::string CmdLine = cmdLine;
					std::transform(CmdLine.begin(), CmdLine.end(), CmdLine.begin(), tolower);	
					std::wstring cmdLineUTF8 = common::utils::from_utf8(CmdLine);
					if (_tcsstr(AppCmdLine.c_str(), cmdLineUTF8.c_str()) != 0)
					{
						if (!bCreate) // BaseProfile
						{					
							_tcscpy_s<MAX_PATH>(gInfo.Params, cmdLineUTF8.c_str());
							FileFound = true;
							profileNode = node;
						}
						else if (_tcscmp(gInfo.Params, cmdLineUTF8.c_str()) == 0)
						{
							FileFound = true;
							profileNode = node;
						}
					}
				}
				else if (!bCreate || _tcscmp(gInfo.Params, L"") == 0)
				{
					FileFound = true;
					profileNode = node;
				}
			}
		}
		if (FileFound)
		{
			// Real XML profile match. Set per-source flag so diagnostics
			// can distinguish Base / Community / User matches separately,
			// not just "matched or not."
			switch (profileSource)
			{
			case 1:  gInfo.bMatchedInCommunity = true; break;
			case 2:  gInfo.bMatchedInUser      = true; break;
			default: gInfo.bMatchedInBase      = true; break;
			}
			if (bChangeProfileName)
			{
				// The matched <Profile> may have no Name attribute; guard against
				// from_utf8(NULL) -> std::string(NULL) (UB).
				const char* profName = node->ToElement()->Attribute("Name");
				if (profName)
					_tcscpy_s<MAX_PATH>(gInfo.ProfileName,
						common::utils::from_utf8(profName).c_str());
			}
			else
			{
				node->ToElement()->SetAttribute("Name",
					common::utils::to_utf8(gInfo.ProfileName).c_str() );
			}
			ReadProfilePart1Data(node);
			break;
		}
	}
	if (!FileFound)
	{
		DEBUG_MESSAGE(_T("Profile not founded\n"));
		if(!bCreate)
		{
			delete doc;
			doc = NULL;
		}
		return;
	}
}

void ReadProfilesRouterType()
{
	TCHAR szApplicationFileName[MAX_PATH];
	_tcscpy_s<MAX_PATH>(szApplicationFileName, gInfo.ApplicationFileName);
	_tcslwr_s<MAX_PATH>(szApplicationFileName);
	TCHAR szProfilesFileName[MAX_PATH];
	TCHAR szPath[MAX_PATH];

	_tcscpy_s<MAX_PATH>(gInfo.ProfileName, _T(""));
	_tcscpy_s<MAX_PATH>(gInfo.Params, _T(""));
	if (iz3d::resources::GetAllUsersDirectory( szPath ))
	{
		_stprintf_s<MAX_PATH>(szProfilesFileName, _T("%s\\BaseProfile.xml"), szPath);
		DEBUG_MESSAGE(_T("Base profile:\n"));
		ReadProfileRouterType(szApplicationFileName, szProfilesFileName, g_docSystemProfiles, g_nodeSystemProfile, false, 0 /*Base*/);
		// CommunityProfile.xml was retired in 0.4.0: Akshay commits DX11
		// profile fixes straight into BaseProfile.xml, which eliminated the
		// need for a separate community tier. UserProfile.xml below is the
		// only user-side override channel we still read. The loader call is
		// kept out intentionally -- the file was never shipped by any wiz3D
		// deploy, and the empty fallback it provided only ran if BaseProfile
		// failed to parse (which would be a bigger problem anyway).
	}

	// 0.4.3: UserProfile.xml now lives next to the game exe (same folder as
	// BaseProfile.xml), replacing the %AppData%\wiz3D\ location used through
	// 0.4.2. Benefits: per-game isolation (TinTin fixes don't leak into Crysis),
	// discoverability (users expect profiles alongside the install), and the
	// Numpad 4 save toast can point at a path the user can open with one
	// alt-tab to Explorer.
	//
	// 0.4.4: write-permission fallback. Installs under Program Files, Steam
	// shared libraries on a read-only drive, or anywhere the game folder's
	// ACLs block the user's write access, can't persist UserProfile.xml next
	// to the exe. Probe the game folder for write access once at load; if it
	// fails, fall back to the legacy %AppData%\wiz3D\UserProfile.xml location
	// (per-user writable by definition). The TinyXML doc's SaveFile() then
	// uses whichever path we settled on throughout the session.
	//
	// Migration: if a legacy %AppData%\wiz3D\UserProfile.xml still exists and
	// the chosen location doesn't, copy it over on first boot so the user's
	// existing fixes are preserved.
	{
		TCHAR exeDir[MAX_PATH];
		_tcscpy_s<MAX_PATH>(exeDir, gInfo.ApplicationFileName);
		PathRemoveFileSpec(exeDir);
		TCHAR gameFolderPath[MAX_PATH];
		_stprintf_s<MAX_PATH>(gameFolderPath, _T("%s\\UserProfile.xml"), exeDir);

		// Game-folder write-access probe: try to open the target file for
		// writing without creating it (reveals ACL denial without littering
		// the folder); if the file doesn't exist, probe the folder by
		// creating + deleting a transient .wiz3D_write_probe file. Either
		// failure path => use the AppData fallback.
		bool gameFolderWritable = false;
		{
			HANDLE h = CreateFile(gameFolderPath, GENERIC_WRITE,
			                      FILE_SHARE_READ | FILE_SHARE_WRITE,
			                      NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
			if (h != INVALID_HANDLE_VALUE)
			{
				gameFolderWritable = true;
				CloseHandle(h);
			}
			else if (GetLastError() == ERROR_FILE_NOT_FOUND)
			{
				// File doesn't exist yet -- probe the parent directory.
				TCHAR probe[MAX_PATH];
				_stprintf_s<MAX_PATH>(probe, _T("%s\\.wiz3D_write_probe"), exeDir);
				HANDLE hp = CreateFile(probe, GENERIC_WRITE, 0, NULL,
				                       CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, NULL);
				if (hp != INVALID_HANDLE_VALUE)
				{
					gameFolderWritable = true;
					CloseHandle(hp);
					DeleteFile(probe);
				}
			}
		}

		TCHAR userProfilePath[MAX_PATH];
		if (gameFolderWritable)
		{
			_tcscpy_s<MAX_PATH>(userProfilePath, gameFolderPath);
		}
		else
		{
			// Fall back to %AppData%\wiz3D\UserProfile.xml. GetCurrentUserDirectory
			// creates the wiz3D subdir if absent; if that itself fails (very
			// unusual) fall through to the game-folder path so the error
			// surface stays in the toast rather than a hidden no-op.
			if (iz3d::resources::GetCurrentUserDirectory(userProfilePath))
			{
				PathAppend(userProfilePath, _T("UserProfile.xml"));
				DEBUG_MESSAGE(_T("Game folder not writable; using AppData fallback: %s\n"),
				              userProfilePath);
			}
			else
			{
				_tcscpy_s<MAX_PATH>(userProfilePath, gameFolderPath);
				DEBUG_MESSAGE(_T("Game folder not writable and AppData unavailable; writes will fail: %s\n"),
				              userProfilePath);
			}
		}

		// Legacy migration: if the chosen path has no file yet but the
		// legacy %AppData% location does, copy it over so the user's
		// existing fixes are preserved on first boot after 0.4.3.
		if (GetFileAttributes(userProfilePath) == INVALID_FILE_ATTRIBUTES)
		{
			TCHAR legacyPath[MAX_PATH];
			if (iz3d::resources::GetCurrentUserDirectory(legacyPath))
			{
				PathAppend(legacyPath, _T("UserProfile.xml"));
				// Skip the self-copy edge case when the chosen path IS the legacy path.
				if (_tcsicmp(legacyPath, userProfilePath) != 0 &&
				    GetFileAttributes(legacyPath) != INVALID_FILE_ATTRIBUTES)
				{
					// Braces matter: in FINAL_RELEASE builds DEBUG_MESSAGE expands
					// to `if (FALSE) __noop`, which turns a bare `if ... else`
					// around two DEBUG_MESSAGE calls into a dangling-else parse
					// error (C2181). Always wrap in blocks.
					if (CopyFile(legacyPath, userProfilePath, FALSE))
					{
						DEBUG_MESSAGE(_T("Migrated legacy UserProfile.xml: %s -> %s\n"),
						              legacyPath, userProfilePath);
					}
					else
					{
						DEBUG_MESSAGE(_T("Legacy UserProfile.xml copy failed (err=%lu): %s\n"),
						              GetLastError(), legacyPath);
					}
				}
			}
		}

		DEBUG_MESSAGE(_T("User profile: %s\n"), userProfilePath);
		ReadProfileRouterType(szApplicationFileName, userProfilePath, g_docUserProfiles, g_nodeUserProfile, true, 2 /*User*/);
	}

	if (gInfo.ProfileName[0] == '\0')
	{
		const TCHAR* ch = _tcsrchr(gInfo.ApplicationFileName, '\\') + 1;
		DWORD len = (DWORD)(_tcsrchr(gInfo.ApplicationFileName, '.') - ch);
		_tcsncpy_s<MAX_PATH>(gInfo.ProfileName, ch, len);
		gInfo.ProfileName[len] = '\0';
	}
}

// The legacy <SeparationScale> strength trim: read and ignored (a separation's sign follows the convergence's).
static float s_legacySeparationScale = 1.f;

// One <Preset> as one profile layer gave it. The layers' presets are applied in reading order once every layer is read
// (ApplyPresetLayers), so converting a legacy preset sees the game's final VertexShaderModificationMethod wherever that
// was set.
struct PresetLayer
{
	int		Index;
	bool	HasConvergence, HasDepthAssist;
	float	Convergence;
	int		DepthAssist;
	// The legacy elements, used only when the preset has no <Convergence>.
	bool	HasStereoBase, HasOneDivZps, HasAutoFocus;
	float	StereoBase, OneDivZps;
	bool	AutoFocus;
	bool	IsLegacy() const { return !HasConvergence && (HasStereoBase || HasOneDivZps || HasAutoFocus); }
};
static std::vector<PresetLayer> s_presetLayers;

// <DepthAssist Value="AutoConvergence|AutoFocus|Off"/>, any case, or the DepthAssistMode number.
static bool ParseDepthAssist(const char* value, int& mode)
{
	if (!value)
		return false;
	if (_stricmp(value, "Off") == 0 || strcmp(value, "0") == 0)
		mode = DEPTH_ASSIST_OFF;
	else if (_stricmp(value, "AutoConvergence") == 0 || strcmp(value, "1") == 0)
		mode = DEPTH_ASSIST_AUTOCONVERGENCE;
	else if (_stricmp(value, "AutoFocus") == 0 || strcmp(value, "2") == 0)
		mode = DEPTH_ASSIST_AUTOFOCUS;
	else
		return false;
	return true;
}

static const char* DepthAssistName(int mode)
{
	switch (mode)
	{
	case DEPTH_ASSIST_OFF:			return "Off";
	case DEPTH_ASSIST_AUTOFOCUS:	return "AutoFocus";
	default:						return "AutoConvergence";
	}
}

static bool QueryFiniteFloat(TiXmlElement* elem, float& value)
{
	float v;
	if (!elem || elem->QueryFloatAttribute("Value", &v) != TIXML_SUCCESS || !_finite(v))
		return false;
	value = v;
	return true;
}

static PresetLayer ReadPresetLayer(TiXmlElement* item, int index)
{
	PresetLayer l = {};
	l.Index = index;
	TiXmlElement* pitem = item->FirstChildElement("Convergence");
	// A zero-parallax plane at 0 does not exist: such a <Convergence> is ignored.
	l.HasConvergence = QueryFiniteFloat(pitem, l.Convergence) && l.Convergence != 0.f;
	pitem = item->FirstChildElement("DepthAssist");
	if (pitem)
	{
		l.HasDepthAssist = ParseDepthAssist(pitem->Attribute("Value"), l.DepthAssist);
		if (!l.HasDepthAssist)
		{
			DEBUG_MESSAGE(_T("Preset %d: unknown DepthAssist value ignored\n"), index);
		}
	}
	pitem = item->FirstChildElement("StereoBase");
	l.HasStereoBase = QueryFiniteFloat(pitem, l.StereoBase);
	pitem = item->FirstChildElement("One_div_ZPS");
	l.HasOneDivZps = QueryFiniteFloat(pitem, l.OneDivZps);
	pitem = item->FirstChildElement("AutoFocusEnable");
	l.HasAutoFocus = pitem && QueryBoolAsInt(pitem, "Value", &l.AutoFocus) == TIXML_SUCCESS;
	s_presetLayers.push_back(l);
	return l;
}

// Each layer changes only the fields its preset names; the others keep what the lower layers gave that preset index.
//
// A legacy preset (StereoBase / One_div_ZPS / AutoFocusEnable and no <Convergence>) is converted statically: the
// convergence is 1 / One_div_ZPS (One_div_ZPS squared under VertexShaderModificationMethod 2, whose injected code
// squared it; wiz3d::stereo::ConvergenceFromLegacy), and AutoFocusEnable picks AutoFocus or AutoConvergence. A
// <DepthAssist> in the same preset still wins. A legacy preset whose One_div_ZPS is 0 has no convergence and is
// skipped. Its StereoBase counts only towards the game's separation (ReadInputData).
//
// Then presets 1 and 2 take their load-time defaults from preset 0, field by field, wherever no layer named the field:
// half and double its convergence (DerivedPresetConvergence), and its DepthAssist.
static void ApplyPresetLayers()
{
	static bool zeroLogged = false;
	const bool squared = gInfo.VertexShaderModificationMethod == 2;
	bool convergenceSet[3] = {}, depthAssistSet[3] = {};
	for (size_t i = 0; i < s_presetLayers.size(); ++i)
	{
		const PresetLayer& l = s_presetLayers[i];
		CameraPreset& p = gInfo.Input.Preset[l.Index];
		if (l.IsLegacy())
		{
			bool skipped = false;
			if (l.HasOneDivZps)
			{
				float convergence;
				if (wiz3d::stereo::ConvergenceFromLegacy(l.OneDivZps, squared, convergence))
				{
					p.Convergence = convergence;
					convergenceSet[l.Index] = true;
				}
				else
				{
					skipped = true;
					if (!zeroLogged)
					{
						zeroLogged = true;
						DEBUG_MESSAGE(_T("Preset %d: legacy One_div_ZPS is 0, which has no convergence; the preset is skipped\n"),
							l.Index);
					}
				}
			}
			if (l.HasAutoFocus && !skipped)
			{
				p.DepthAssist = l.AutoFocus ? DEPTH_ASSIST_AUTOFOCUS : DEPTH_ASSIST_AUTOCONVERGENCE;
				depthAssistSet[l.Index] = true;
			}
		}
		if (l.HasConvergence)
		{
			p.Convergence = l.Convergence;
			convergenceSet[l.Index] = true;
		}
		if (l.HasDepthAssist)
		{
			p.DepthAssist = l.DepthAssist;
			depthAssistSet[l.Index] = true;
		}
	}
	s_presetLayers.clear();
	const CameraPreset& base = gInfo.Input.Preset[0];
	for (int i = 1; i < 3; ++i)
	{
		if (!convergenceSet[i])
			gInfo.Input.Preset[i].Convergence = wiz3d::stereo::DerivedPresetConvergence(base.Convergence, i);
		if (!depthAssistSet[i])
			gInfo.Input.Preset[i].DepthAssist = base.DepthAssist;
	}
}

void ReadInputData(TiXmlNode* node)
{
	//--- read input parameters ---
	TiXmlElement* item = node->ToElement();
	TiXmlElement* pitem = item->FirstChildElement("ShowWizardAtStartup");
	if (pitem)
		QueryBoolAsInt(pitem, "Value", &gInfo.Input.ShowWizardAtStartup);
	pitem = item->FirstChildElement("SwapEyes");
	if (pitem)
		QueryBoolAsInt(pitem, "Value", &gInfo.Input.SwapEyes);
	pitem = item->FirstChildElement("LaserSightEnable");
	if (pitem)
		QueryBoolAsInt(pitem, "Value", &gInfo.Input.LaserSightEnable);
	// NvAPI bridge: stereo on/off persists in UserProfile so the in-game
	// 3D Vision-style toggle round-trips across sessions (and across the
	// launcher/game split for titles like Batman AA).
	pitem = item->FirstChildElement("StereoActive");
	if (pitem)
		QueryBoolAsInt(pitem, "Value", &gInfo.Input.StereoActive);
	// One per game (Num +/-), default in Config.xml's DefaultProfile. A magnitude: a negative value is read as its
	// magnitude (DataInput::Separation). Applied after this layer's presets, below.
	float separation;
	const bool hasSeparation = QueryFiniteFloat(item->FirstChildElement("Separation"), separation);
	// One per game (Alt+Num +/-), default in Config.xml's DefaultProfile.
	float budget;
	if (QueryFiniteFloat(item->FirstChildElement("AutoConvergenceBudget"), budget))
	{
		if (budget < MIN_AUTOCONVERGENCE_BUDGET) budget = MIN_AUTOCONVERGENCE_BUDGET;
		if (budget > MAX_AUTOCONVERGENCE_BUDGET) budget = MAX_AUTOCONVERGENCE_BUDGET;
		gInfo.Input.AutoConvergenceBudget = budget;
	}
	// The legacy global convergence offset has no meaning for the clip-space pair: it is dropped (WriteInputData
	// removes it from UserProfile.xml).
	float convergenceShift = 0.f;
	if (QueryFiniteFloat(item->FirstChildElement("ConvergenceShift"), convergenceShift) && convergenceShift != 0.f)
	{
		static bool logged = false;
		if (!logged)
		{
			logged = true;
			DEBUG_MESSAGE(_T("Legacy ConvergenceShift %f ignored: convergence is the preset's Convergence now\n"),
				convergenceShift);
		}
	}
	const bool userProfile = (node == g_nodeUserProfile);
	int legacyPresets = 0, legacyZeroBase = 0;
	node = node->FirstChild("Presets");
	if (node)
	{
		// The preset the game was saved on; a user profile saved without it was tuned on preset 0, the old default.
		if (userProfile)
		{
			int active = 0;
			node->ToElement()->QueryIntAttribute("Active", &active);
			if (active >= 0 && active < 3)
				gInfo.Input.ActivePreset = active;
		}
		for( item = node->FirstChildElement("Preset"); item; item = item->NextSiblingElement("Preset") )
		{
			int i = -1;
			item->QueryIntAttribute("Index", &i);
			if (i >= 0 && i < 3)
			{
				const PresetLayer l = ReadPresetLayer(item, i);
				if (l.IsLegacy())
				{
					++legacyPresets;
					if (l.HasStereoBase && l.StereoBase == 0.f)
						++legacyZeroBase;
				}
			}
		}
	}
	// A legacy preset's separation is discarded, except that a layer whose legacy presets all had StereoBase 0 rendered
	// no depth: the game's separation becomes 0. This layer's own <Separation> still wins.
	if (legacyPresets && legacyPresets == legacyZeroBase)
		gInfo.Input.Separation = 0.f;
	if (hasSeparation)
	{
		separation = fabsf(separation);
		gInfo.Input.Separation = separation > MAX_SEPARATION ? MAX_SEPARATION : separation;
	}
}

TiXmlNode* GetNode(const char *appFileNameUTF8, TiXmlNode* &profileNode)
{
	if (g_nodeUserProfile)
	{
		profileNode = g_nodeUserProfile;
		return profileNode;
	}
	else
	{
		if (g_docUserProfiles)
		{
			profileNode = g_docUserProfiles->FirstChild( "Profiles" );
			TiXmlElement item = TiXmlElement("Profile");
			item.SetAttribute("Name", common::utils::to_utf8(gInfo.ProfileName));
			TiXmlElement fileItem = TiXmlElement("File");
			fileItem.SetAttribute("Name", strrchr(appFileNameUTF8, '\\') + 1);
			if (_tcscmp(gInfo.Params, _T("")) != 0)
				fileItem.SetAttribute("CmdLine", common::utils::to_utf8(gInfo.Params).c_str());
			item.InsertEndChild(fileItem);
			g_nodeUserProfile = profileNode->InsertEndChild(item);
			profileNode = g_nodeUserProfile;
		}
		else
			profileNode = NULL;
		return profileNode;
	}
}

TiXmlElement* FindOrCreateElement(TiXmlNode* pNode, const char* value)
{
	TiXmlElement* pitem = pNode->FirstChildElement(value);
	if (pitem == NULL)
		pitem = pNode->InsertEndChild(TiXmlElement(value))->ToElement();
	return pitem;
}

// Value="..." with the shortest text that reads back as the same float.
static void SetFloatValue(TiXmlElement* elem, float value)
{
	char text[32];
	for (int digits = 6; digits <= 9; ++digits)
	{
		_snprintf_s(text, _TRUNCATE, "%.*g", digits, value);
		if ((float)atof(text) == value)
			break;
	}
	elem->SetAttribute("Value", text);
}

void WriteInputData(DataInput* overrideInput)
{
	TiXmlNode* node = 0;
	//--- save camera parameters ---
	if(!overrideInput || !GetNode(common::utils::to_utf8(gInfo.ApplicationFileName).c_str(), node))
		return;

	TiXmlElement* pitem = FindOrCreateElement(node, "ShowWizardAtStartup");
	pitem->SetAttribute("Value", overrideInput->ShowWizardAtStartup);
	pitem = FindOrCreateElement(node, "SwapEyes");
	pitem->SetAttribute("Value", overrideInput->SwapEyes);
	pitem = FindOrCreateElement(node, "LaserSightEnable");
	pitem->SetAttribute("Value", overrideInput->LaserSightEnable);
	pitem = FindOrCreateElement(node, "StereoActive");
	pitem->SetAttribute("Value", overrideInput->StereoActive);
	SetFloatValue(FindOrCreateElement(node, "Separation"), overrideInput->Separation);
	SetFloatValue(FindOrCreateElement(node, "AutoConvergenceBudget"), overrideInput->AutoConvergenceBudget);
	// The legacy global convergence offset, which the reader ignores.
	while (TiXmlElement* legacy = node->FirstChildElement("ConvergenceShift"))
		node->RemoveChild(legacy);
	// Only the clip-space elements are written, all three presets in full: a preset read in the legacy form is saved
	// converted, and one derived from preset 0 is saved as it is now.
	TiXmlNode* node2 = node->FirstChild("Presets");
	if (!node2)
		node2 = node->InsertEndChild(TiXmlElement("Presets"));
	else 
		node2->Clear();
	node2->ToElement()->SetAttribute("Active", overrideInput->ActivePreset);
	for( int i = 0; i < 3; i++ )
	{
		TiXmlElement* item = node2->InsertEndChild(TiXmlElement("Preset"))->ToElement();
		item->SetAttribute("Index", i);
		SetFloatValue(item->InsertEndChild(TiXmlElement("Convergence"))->ToElement(), overrideInput->Preset[i].Convergence);
		pitem = item->InsertEndChild(TiXmlElement("DepthAssist"))->ToElement();
		pitem->SetAttribute("Value", DepthAssistName(overrideInput->Preset[i].DepthAssist));
	}
	g_docUserProfiles->SaveFile();
}

// 0.5.0 ShaderHunter Numpad 4 handler path. Keeps the XML write inside S3DAPI
// so the ticpp-shim-linked wrapper DLLs don't walk our plain-TinyXML nodes
// (same reason GetOutputConfigXml exists — see its comment).
bool SaveMonoShaderCRCToUserProfile(DWORD crc, int stage)
{
	if (!crc) return false;
	if (stage != 0 && stage != 1) return false;

	// Hot-apply to g_ProfileData so the stereo pipeline treats the shader
	// as mono on the very next draw. m_Multiplier == 0 is the legacy DX9
	// mono path (BaseStereoRenderer_Main applies it per-draw); m_bSkipStereo
	// is the PR#31 DX11 right-eye-CB-skip path (Context11Proxy::EditRightCBs
	// consults it). Setting both covers every pipeline.
	ShaderProfileData& prof = (stage == 0)
		? g_ProfileData.VSCRCData[crc]
		: g_ProfileData.PSCRCData[crc];
	bool addedToMap = (prof.m_Multiplier != 0.0f) || !prof.m_bSkipStereo;
	prof.m_Multiplier = 0.0f;
	prof.m_bSkipStereo = true;

	// Persist to UserProfile.xml so the fix survives a restart.
	if (!g_docUserProfiles)
		return addedToMap;   // in-memory hot-apply still worked

	TiXmlNode* profileNode = NULL;
	if (!GetNode(common::utils::to_utf8(gInfo.ApplicationFileName).c_str(), profileNode)
	    || !profileNode)
		return addedToMap;

	// Find or create the <Mono> child.
	TiXmlElement* monoElem = profileNode->FirstChildElement("Mono");
	if (!monoElem)
		monoElem = profileNode->InsertEndChild(TiXmlElement("Mono"))->ToElement();
	if (!monoElem)
		return addedToMap;

	const char* tagName = (stage == 0) ? "VertexShader" : "PixelShader";

	// Dedupe: skip if the same CRC is already listed.
	char crcText[16];
	sprintf_s(crcText, "0x%08X", (unsigned)crc);
	for (TiXmlElement* e = monoElem->FirstChildElement(tagName); e; e = e->NextSiblingElement(tagName))
	{
		const char* existing = e->Attribute("CRC");
		if (!existing) continue;
		DWORD existingCrc = 0;
		if (sscanf_s(existing, "0x%x", &existingCrc) == 1 && existingCrc == crc)
			return false;   // already in the file; map was already set too
	}

	TiXmlElement entry(tagName);
	entry.SetAttribute("CRC", crcText);
	monoElem->InsertEndChild(entry);
	g_docUserProfiles->SaveFile();
	return true;
}

bool IsMonoShaderCRCInUserProfile(DWORD crc, int stage)
{
	if (!crc) return false;
	if (stage != 0 && stage != 1) return false;
	if (!g_docUserProfiles) return false;

	TiXmlNode* profileNode = NULL;
	if (!GetNode(common::utils::to_utf8(gInfo.ApplicationFileName).c_str(), profileNode)
	    || !profileNode)
		return false;

	TiXmlElement* monoElem = profileNode->FirstChildElement("Mono");
	if (!monoElem) return false;

	const char* tagName = (stage == 0) ? "VertexShader" : "PixelShader";
	for (TiXmlElement* e = monoElem->FirstChildElement(tagName); e; e = e->NextSiblingElement(tagName))
	{
		const char* existing = e->Attribute("CRC");
		if (!existing) continue;
		DWORD existingCrc = 0;
		if (sscanf_s(existing, "0x%x", &existingCrc) == 1 && existingCrc == crc)
			return true;
	}
	return false;
}

bool RemoveMonoShaderCRCFromUserProfile(DWORD crc, int stage)
{
	if (!crc) return false;
	if (stage != 0 && stage != 1) return false;

	// Hot-revert the g_ProfileData entry so stereo renders normally again
	// on the next draw. If the entry has no other state (nothing from
	// BaseProfile / CommunityProfile set it), erase it entirely; otherwise
	// just clear the mono flags and leave whatever else was there.
	ShaderProfileDataMap& map = (stage == 0)
		? g_ProfileData.VSCRCData
		: g_ProfileData.PSCRCData;
	auto it = map.find(crc);
	if (it != map.end())
	{
		it->second.m_Multiplier = 1.0f;
		it->second.m_bSkipStereo = false;
	}

	// Remove from UserProfile.xml. Dedup is already enforced on insert so at
	// most one entry per CRC exists; we still erase_if-walk to be safe
	// against earlier format variants.
	if (!g_docUserProfiles) return it != map.end();   // in-memory hot-revert still worked

	TiXmlNode* profileNode = NULL;
	if (!GetNode(common::utils::to_utf8(gInfo.ApplicationFileName).c_str(), profileNode)
	    || !profileNode)
		return it != map.end();

	TiXmlElement* monoElem = profileNode->FirstChildElement("Mono");
	if (!monoElem) return false;

	const char* tagName = (stage == 0) ? "VertexShader" : "PixelShader";
	bool removed = false;
	TiXmlElement* e = monoElem->FirstChildElement(tagName);
	while (e)
	{
		TiXmlElement* next = e->NextSiblingElement(tagName);
		const char* existing = e->Attribute("CRC");
		DWORD existingCrc = 0;
		if (existing && sscanf_s(existing, "0x%x", &existingCrc) == 1 && existingCrc == crc)
		{
			monoElem->RemoveChild(e);
			removed = true;
		}
		e = next;
	}
	if (removed)
		g_docUserProfiles->SaveFile();
	return removed;
}

void ReadShaderData( TiXmlElement* elem, int shaderType, float fMultiplier, float fConvergenceShift );
void ReadVectorData( TiXmlElement* itemElement, float fMultiplier )
{
	struct CRC_VECTORS
	{
		char *szItem;
		ResourcesCRCMultiplierMapBySize *pVector;
	};
	CRC_VECTORS pVecItems[] = 
	{
		{ "Texture",	&g_ProfileData.TextureCRCMultiplier },
		{ "Mesh",		&g_ProfileData.MeshCRCMultiplier },
	};

	float fConvergenceShift = 0.0f;
	itemElement->QueryFloatAttribute("ConvergenceShift", &fConvergenceShift);

	for( TiXmlElement* elem = itemElement->FirstChildElement(); elem; elem = elem->NextSiblingElement() )
	{
		if (fMultiplier == 0.0f)
		{
			if ( strcmp( elem->Value(), "RHW" ) == 0 )
			{
				float fRHW = 0.0f;
				if (elem->QueryFloatAttribute("Value", &fRHW)==TIXML_SUCCESS)
				{
					g_ProfileData.MonoRHWValues.insert(fRHW);
				}
				continue;
			}
		}
		bool bVS = strcmp( elem->Value(), "VertexShader" ) == 0;
		bool bPS = strcmp( elem->Value(), "PixelShader" ) == 0;
		bool bGS = strcmp( elem->Value(), "GeometryShader" ) == 0;
		bool bWeapon = strcmp( elem->Value(), "Weapon" ) == 0;
		if ( bVS || bPS || bGS )
			ReadShaderData(elem, bVS ? 1 : (bPS ? 2 : 3), fMultiplier, fConvergenceShift);
		else if ( bWeapon )
		{
			g_ProfileData.WeaponMultiplier.m_Multiplier = fMultiplier;
			g_ProfileData.WeaponMultiplier.m_ConvergenceShift = fConvergenceShift;
			g_ProfileData.WeaponMaxZ = 0.5f;
			elem->QueryFloatAttribute("MaxZ", &g_ProfileData.WeaponMaxZ);
		}
		else
		{
			for (int i = 0; i < _countof(pVecItems); i++)
			{
				if ( strcmp( elem->Value(), pVecItems[i].szItem ) == 0 )
				{
					DWORD Size;
					if (elem->QueryIntAttribute("Size", (int*)&Size) != TIXML_SUCCESS)
						Size = 0;
					ResourcesCRCMultiplierMapWithSize item(Size, ResourceCRCMultiplierMap());
					pVecItems[i].pVector->insert(item);
					ResourcesCRCMultiplierMapBySize::iterator iter = pVecItems[i].pVector->find(Size);
					const char* CRC = elem->Attribute("CRC");
					if (CRC)
					{
						DWORD dwValue = 0;
						sscanf_s(CRC, "0x%x", &dwValue);

						ResourceProfileData* pProfile = &iter->second[dwValue];
						pProfile->m_Multiplier = fMultiplier;
						pProfile->m_ConvergenceShift = fConvergenceShift;
					}
					break;
				}
			}
		}
	}
}

// An element with no rule here: its attributes, for the wrapper's per-game features (ProfileData::FeatureEntries).
static void ReadFeatureEntry( TiXmlElement* itemElement )
{
	// Read elsewhere: the profile match, ReadProfilePart1Data, ReadInputData, the engine include, the config's GlobalSettings.
	static const char* const kReadElsewhere[] = { "File", "Engine", "Presets", "RouterType", "EnableStereo", "DisableD3D10Driver",
		"AlternativeSetFullscreenStateOrder", "RenewHookMode", "DontLockMouse", "ShowWizardAtStartup", "SwapEyes",
		"LaserSightEnable", "StereoActive", "EnableAutoImplicitLayer", "Separation", "AutoConvergenceBudget" };
	for (int i = 0; i < _countof(kReadElsewhere); i++)
		if ( strcmp( itemElement->Value(), kReadElsewhere[i] ) == 0 )
			return;
	std::map<std::string, std::string>& entry = g_ProfileData.FeatureEntries[itemElement->Value()];
	for (const TiXmlAttribute* a = itemElement->FirstAttribute(); a; a = a->Next())
		entry[a->Name()] = a->Value();
	// Its child elements in order, as "Name/1", "Name/2"... with the child's own name under "@" (a later profile part
	// replaces the whole list).
	const std::string prefix = std::string(itemElement->Value()) + "/";
	for (auto it = g_ProfileData.FeatureEntries.lower_bound(prefix);
		 it != g_ProfileData.FeatureEntries.end() && it->first.compare(0, prefix.size(), prefix) == 0; )
		it = g_ProfileData.FeatureEntries.erase(it);
	int n = 0;
	for (TiXmlElement* child = itemElement->FirstChildElement(); child; child = child->NextSiblingElement())
	{
		std::map<std::string, std::string>& c = g_ProfileData.FeatureEntries[prefix + std::to_string(++n)];
		c["@"] = child->Value();
		for (const TiXmlAttribute* a = child->FirstAttribute(); a; a = a->Next())
			c[a->Name()] = a->Value();
	}
}

void ReadProfilePart2Data(TiXmlNode* node)
{
	if (!node)
		return;
	if (TiXmlNode* engine = EngineNode(node))
		ReadProfilePart2Data(engine);

	TiXmlElement* itemElement = 0;
	static XmlValue pValItems[] = 
	{
		DECLARE_BVALUE(ShowFPS),
		DECLARE_IVALUE(ShowOSD),
		DECLARE_IVALUE(SeparationMode),
		DECLARE_IVALUE(FrustumAdjustMode),
		DECLARE_FVALUE(BlackAreaWidth),
		DECLARE_IVALUE(PresenterSleepTime),
		DECLARE_FVALUE(PresenterFlushTime),
		DECLARE_FVALUE(PresenterMaxLagPercent),
		DECLARE_IVALUE(DeviceMode),
		DECLARE_IVALUE(MultiWindowsMode),
		DECLARE_IVALUE(ModeObtainingDepthBuffer),
		DECLARE_BVALUE(DisableFullscreenModeEmulation),
		DECLARE_BVALUE(ForceVSyncOff),
		DECLARE_BVALUE(EnableAA),
		DECLARE_BVALUE(WideRenderTarget),
		DECLARE_BVALUE(CommandBuffering),
		DECLARE_BVALUE(RenderTargetBuffering),
		// 0=never stereo, 1=always stereo, 2=heuristic (size/shape/MonoRT-flag aware).
		// Default 2. Setting to 1 force-flags every RT as stereo — useful for
		// games where the heuristic excludes intermediate RTs that should be
		// stereo (causes "scene mono, only UI stereo" symptom).
		DECLARE_IVALUE(RenderTargetCreationMode),
		DECLARE_BVALUE(MonoRenderTargetTextures),
		DECLARE_BVALUE(MonoRenderTargetSurfaces),
		DECLARE_BVALUE(MonoDepthStencilTextures),
		DECLARE_BVALUE(MonoDepthStencilSurfaces),
		DECLARE_BVALUE(AlwaysModifyShaders),
		DECLARE_BVALUE(TryModifyAllShaders),
		DECLARE_IVALUE(VSSeparationUpdateMode),
		DECLARE_IVALUE(VertexShaderModificationMethod),
		DECLARE_BVALUE(ModifyIncorrectProjectionShaders),
		DECLARE_BVALUE(AlwaysUseDefaultProjectionMatrixForVS),
		DECLARE_BVALUE(CreateOneComponentRTInMono),
		DECLARE_BVALUE(CreateSquareRTInMono),
		DECLARE_BVALUE(CreateRTThatLessThanBBInMono),
		DECLARE_BVALUE(CreateSquareDSInMono),
		DECLARE_BVALUE(CreateDSThatLessThanBBInMono),
		DECLARE_BVALUE(CreateBigSquareRTInStereo),
		DECLARE_BVALUE(CreateBigSquareDSInStereo),
		DECLARE_BVALUE(DisableNVCSTextureInWRTMode),
		DECLARE_IVALUE(RenderToRightInMono),
		DECLARE_IVALUE(GameSpecific),
		DECLARE_BVALUE(HideAdditionalAdapters),
		DECLARE_BVALUE(MonoFixedPipeline),
		DECLARE_IVALUE(MonoFixedPipelineCheckingMethodIndex),
		DECLARE_BVALUE(MonoDrawFromMemory),
		DECLARE_BVALUE(MonoRHWPipeline),
		DECLARE_IVALUE(MonoRHWCheckingMethodIndex),
		DECLARE_BVALUE(RenderNonMatrixShadersInMono),
		DECLARE_BVALUE(RenderIncorrectProjectionShadersInMono),
		DECLARE_BVALUE(DX10MonoNonIndexedDraw),
		DECLARE_IVALUE(RHWModificationMethod),
		DECLARE_BVALUE(UseSimpleStereoProjectionMethod),
		DECLARE_BVALUE(SkipCheckOrthoMatrix),
		DECLARE_BVALUE(CheckOnlyProjectionMatrix),
		DECLARE_BVALUE(CheckExistenceInverseMatrix),
		DECLARE_BVALUE(CheckShadowMatrix),
		DECLARE_BVALUE(CheckInverseLR),
		DECLARE_BVALUE(FixNone16x9TextPosition),
		// Per game: deferred titles need the inverse hunt, others can be hurt by it; draw-time patching changes every patch.
		DECLARE_BVALUE(DetectInverseMatrix),
		DECLARE_BVALUE(PatchConstantsAtDraw),
		DECLARE_BVALUE(DisableAutoUpscale),
		{ "SeparationScale", (void *)&s_legacySeparationScale, vtFloat },	// legacy, read and ignored
		DECLARE_FVALUE(ScaleSeparationForSmallViewPorts),
		DECLARE_IVALUE(SearchFrameSizeX),
		DECLARE_IVALUE(SearchFrameSizeY),
		DECLARE_FVALUE(ShiftSpeed),
		DECLARE_FVALUE(Max_ABS_rZPS),	// legacy, read and no longer used (GlobalInfo::Max_ABS_rZPS)
		DECLARE_FVALUE(FrameYCoordinate),
		DECLARE_BVALUE(DepthAssistDepthBuffer),
		DECLARE_IVALUE(LaserSightIconIndex),
		DECLARE_SVALUE(CustomLaserSightIconPath),
		DECLARE_FVALUE(LaserSightXCoordinate),
		DECLARE_FVALUE(LaserSightYCoordinate),
	};

	float fMultiplier = 0.0f;
	for( itemElement = node->FirstChildElement(); itemElement; itemElement = itemElement->NextSiblingElement() )
	{
		int i;
		bool ValueFound = false;
		bool VectorFound = false;
		for (i = 0; i < _countof(pValItems); i++)
		{
			if ( strcmp( itemElement->Value(), pValItems[i].pName ) == 0 )
			{
				ValueFound = true;
				break;
			}
		}
		if (!ValueFound)
		{
			if ( strcmp( itemElement->Value(), "Mono" ) == 0 )
			{
				fMultiplier = 0.0f;
				VectorFound = true;
			}
			else if ( strcmp( itemElement->Value(), "Stereo" ) == 0 )
			{
				fMultiplier = 1.0f;
				VectorFound = true;
			}
			else if ( strcmp( itemElement->Value(), "Multiplier" ) == 0 )
			{
				itemElement->QueryFloatAttribute("Value", &fMultiplier);
				VectorFound = true;
			}
		}
		if (ValueFound)
		{
			pValItems[i].ReadData(itemElement);
		}
		else if (VectorFound)
		{
			ReadVectorData(itemElement, fMultiplier);
		}
		else if ( strcmp( itemElement->Value(), "AdditionalMatrixName" ) == 0 )
		{
			// std::string(NULL) is UB; skip an <AdditionalMatrixName> with no Value.
			const char* matName = itemElement->Attribute("Value");
			if (matName)
				g_ProfileData.AdditionalMatrixName.push_back(std::string(matName));
		}
		else if ( strcmp( itemElement->Value(), "ShaderPatch" ) == 0 )
		{
			// 0.4.1 ShaderPatch shorthand. Format:
			//   <ShaderPatch CRC="0xABC12345" Stage="VS|PS">
			//     <SkipStereo/>
			//   </ShaderPatch>
			// Current primitives: SkipStereo. More (PatchCB, ScaleCB, ...)
			// to follow when the shader-override pipeline lands in 0.5.0.
			// Unknown child tags are silently ignored so a profile authored
			// against a newer wiz3D still loads on an older build (the fix
			// won't apply, but the game still runs).
			const char* crcStr   = itemElement->Attribute("CRC");
			const char* stageStr = itemElement->Attribute("Stage");
			if (!crcStr || !stageStr) continue;
			DWORD crc = 0;
			sscanf_s(crcStr, "0x%x", &crc);
			if (!crc) continue;
			ShaderProfileData* pProfile = nullptr;
			if      (!strcmp(stageStr, "VS")) pProfile = &g_ProfileData.VSCRCData[crc];
			else if (!strcmp(stageStr, "PS")) pProfile = &g_ProfileData.PSCRCData[crc];
			else if (!strcmp(stageStr, "GS")) pProfile = &g_ProfileData.GSCRCData[crc];
			if (!pProfile) continue;
			for ( TiXmlElement* op = itemElement->FirstChildElement(); op; op = op->NextSiblingElement() )
			{
				if (strcmp(op->Value(), "SkipStereo") == 0)
				{
					// 0.4.3: SkipStereo now cross-wrapper. DX11 reads
					// m_bSkipStereo in Context11Proxy's EditRightCBs; DX9
					// also sets m_Multiplier=0 so the legacy BaseStereoRenderer
					// mono-both-eyes path fires. One XML entry, both worlds.
					pProfile->m_bSkipStereo = true;
					pProfile->m_Multiplier = 0.0f;
				}
				else if (strcmp(op->Value(), "SpriteDepth") == 0)
				{
					// 0.5.0 <SpriteDepth/> — XML trigger for Akshay's auto-
					// detected sprite-depth path. See ShaderProfileData.h for
					// the attribute meanings. All three are integer registers
					// (not CRCs); read them from the Numpad 3 capture of the
					// shader. -1 preserves whatever auto-detection found.
					int wi = -1, cb = -1, reg = -1;
					op->QueryIntAttribute("WorldInput", &wi);
					op->QueryIntAttribute("CameraCB",   &cb);
					op->QueryIntAttribute("CameraReg",  &reg);
					if (wi  >= 0) pProfile->m_SpriteWorldInput = wi;
					if (cb  >= 0) pProfile->m_SpriteCameraCB   = cb;
					if (reg >= 0) pProfile->m_SpriteCameraReg  = reg;
				}
				else if (strcmp(op->Value(), "FixedDepth") == 0)
				{
					// 0.5.0 <FixedDepth Value="X"/> — static per-shader depth.
					// VS only. No world-pos input needed. CAC / retro 2D use.
					float v = 0.0f;
					if (op->QueryFloatAttribute("Value", &v) == TIXML_SUCCESS)
						pProfile->m_FixedDepth = v;
				}
				else if (strcmp(op->Value(), "DepthFromCB") == 0)
				{
					// 0.5.0 <DepthFromCB CB="N" OffsetBytes="M"/> — read depth
					// live from a float in a bound CB. VS only.
					int cb = -1, off = -1;
					op->QueryIntAttribute("CB",          &cb);
					op->QueryIntAttribute("OffsetBytes", &off);
					if (cb >= 0) pProfile->m_DepthFromCB_Slot = cb;
					if (off >= 0) pProfile->m_DepthFromCB_OffsetBytes = off;
				}
				else if (strcmp(op->Value(), "ShiftUV") == 0)
				{
					// 0.5.0 <ShiftUV OutputReg="N" Component="x|y" Amount="X"/>
					// Shift a VS output UV register per eye. Component accepts
					// "x" / "y" (defaults to x). VS only.
					int reg = -1;
					float amt = 0.0f;
					op->QueryIntAttribute("OutputReg", &reg);
					op->QueryFloatAttribute("Amount",   &amt);
					if (reg >= 0) pProfile->m_ShiftUV_OutputReg = reg;
					pProfile->m_ShiftUV_Amount = amt;
					const char* comp = op->Attribute("Component");
					pProfile->m_ShiftUV_Component = (comp && comp[0] == 'y') ? 1 : 0;
				}
				else if (strcmp(op->Value(), "ParallaxLayer") == 0)
				{
					// 0.5.0 <ParallaxLayer Depth="0.3" UVShift="0.004" OutputReg="N"/>
					// Flato3D-SR style: combines FixedDepth + ShiftUV in one tag.
					// Depth = static clip-space shift (like FixedDepth Value);
					// UVShift = per-eye UV offset (like ShiftUV Amount);
					// OutputReg (optional, default 1) = the UV output register;
					// Component (optional, default x) = which UV axis to shift.
					// Either/both of Depth / UVShift may be set; the primitive
					// does whichever are active.
					float depth = 0.0f, uv = 0.0f;
					if (op->QueryFloatAttribute("Depth", &depth) == TIXML_SUCCESS)
						pProfile->m_FixedDepth = depth;
					if (op->QueryFloatAttribute("UVShift", &uv) == TIXML_SUCCESS)
					{
						pProfile->m_ShiftUV_Amount = uv;
						int reg = 1;
						op->QueryIntAttribute("OutputReg", &reg);
						pProfile->m_ShiftUV_OutputReg = reg;
						const char* comp = op->Attribute("Component");
						pProfile->m_ShiftUV_Component = (comp && comp[0] == 'y') ? 1 : 0;
					}
				}
				else if (strcmp(op->Value(), "AnimateDepth") == 0)
				{
					// 0.5.0 <AnimateDepth StartDepth="X" EndDepth="Y"
					//                     ProgressCB="N" ProgressOffset="M"/>
					// Lerps between StartDepth and EndDepth by a game-filled
					// 0..1 progress float read from the CB. VS only.
					float sd = 0.0f, ed = 0.0f;
					int cb = -1, off = -1;
					op->QueryFloatAttribute("StartDepth",      &sd);
					op->QueryFloatAttribute("EndDepth",        &ed);
					op->QueryIntAttribute("ProgressCB",        &cb);
					op->QueryIntAttribute("ProgressOffset",    &off);
					pProfile->m_AnimDepth_Start = sd;
					pProfile->m_AnimDepth_End   = ed;
					if (cb  >= 0) pProfile->m_AnimDepth_ProgressCB     = cb;
					if (off >= 0) pProfile->m_AnimDepth_ProgressOffset = off;
				}
				else if (strcmp(op->Value(), "PerEyeTexture") == 0)
				{
					// 0.6.0 <PerEyeTexture Slot="N" LeftCRC="0x..." RightCRC="0x..."/>
					// Right-eye draw substitutes the game's SRV at Slot N for
					// the SRV whose resource hashes to RightCRC. Both texture
					// CRCs come from Numpad 3 Draw-mode capture reports.
					int slot = -1;
					op->QueryIntAttribute("Slot", &slot);
					const char* lcrc = op->Attribute("LeftCRC");
					const char* rcrc = op->Attribute("RightCRC");
					DWORD l = 0, r = 0;
					if (lcrc) sscanf_s(lcrc, "0x%x", &l);
					if (rcrc) sscanf_s(rcrc, "0x%x", &r);
					if (slot >= 0 && l && r) {
						pProfile->m_PerEye_Slot     = slot;
						pProfile->m_PerEye_LeftCRC  = l;
						pProfile->m_PerEye_RightCRC = r;
					}
				}
				else if (strcmp(op->Value(), "OverrideCBValue") == 0)
				{
					// 0.4.3 <OverrideCBValue CB="N" OffsetBytes="M" Value="X"/>
					// Write a float value into a game CB at a specific offset
					// at right-eye draw time. VS only. Most common missing
					// HelixMod primitive — override wrong stereo-related
					// constants, disable broken-under-stereo effects by
					// zeroing a coefficient, etc.
					int cb = -1, off = -1;
					float v = 0.0f;
					op->QueryIntAttribute("CB",          &cb);
					op->QueryIntAttribute("OffsetBytes", &off);
					const bool hasValue =
						(op->QueryFloatAttribute("Value", &v) == TIXML_SUCCESS);
					if (cb >= 0) pProfile->m_OverrideCB_Slot        = cb;
					if (off >= 0) pProfile->m_OverrideCB_OffsetBytes = off;
					if (hasValue) pProfile->m_OverrideCB_Value       = v;
				}
				else if (strcmp(op->Value(), "When") == 0)
				{
					// 0.5.0 <When TextureCRC="0x..."/> — sub-filter. If any
					// <When TextureCRC/> is present under this <ShaderPatch>,
					// the primitives apply only when a draw binds a matching
					// texture. Multiple <When TextureCRC/> entries OR together.
					const char* tc = op->Attribute("TextureCRC");
					if (tc) {
						DWORD v = 0;
						if (sscanf_s(tc, "0x%x", &v) == 1 && v)
							pProfile->m_WhenTextureCRCs.push_back(v);
					}
				}
			}
		}
		else if ( strcmp( itemElement->Value(), "Keys" ) == 0 )
		{
			for( TiXmlElement* itemElement2 = itemElement->FirstChildElement(); itemElement2; itemElement2 = itemElement2->NextSiblingElement() )
			{
				int j;
				bool KeyFound = false;
				for (j = 0; j < _countof(gInfo.HotKeyList); j++)
				{
					if ( strcmp( itemElement2->Value(), gInfo.HotKeyList[j].HotKeyName ) == 0 )
					{
						KeyFound = true;
						break;
					}
				}
				if (KeyFound)
				{
					itemElement2->QueryIntAttribute("Key", (int*)&gInfo.HotKeyList[j].code);
				}
			}
		}
		else
		{
			ReadFeatureEntry(itemElement);
		}
	}
	if (gInfo.DeviceMode == DEVICE_MODE_RESERVED)
		gInfo.DeviceMode = DEVICE_MODE_AUTO;
	if (gInfo.VertexShaderModificationMethod == 2 && (gInfo.AlwaysModifyShaders || gInfo.TryModifyAllShaders))
		gInfo.UseSimpleStereoProjectionMethod = true;
	ReadInputData(node);
}

bool ReadConfig(DWORD Vendor)
{
	g_ProfileData.clear();

	if (g_docConfig == NULL)
		return false;
	TiXmlNode* rootNode = g_docConfig->FirstChild( "Config" );
	TiXmlNode* node = rootNode->FirstChild("Vendors");
	TiXmlElement* itemElement;
	if (node)
	{
		for( itemElement = node->FirstChildElement("Vendor"); itemElement; itemElement = itemElement->NextSiblingElement("Vendor") )
		{
			DWORD VendorVal = 0;
			const char* Value = itemElement->Attribute("Value");
			if (Value)
			{
				sscanf_s(Value, "%x", &VendorVal);
			}
			if (VendorVal == Vendor)
			{
				// A matching <Vendor> with no Name attribute would hit
				// to_unicode_simple(NULL) -> std::string(NULL) (UB).
				const char* vendorName = itemElement->Attribute("Name");
				if (vendorName)
					_tcscpy_s<_countof(gInfo.Vendor)>(gInfo.Vendor,
						common::utils::to_unicode_simple( vendorName ).c_str() );
				break;
			}
		}
		if (gInfo.Vendor[0] == '\0')
			_tcscpy_s<_countof(gInfo.Vendor)>(gInfo.Vendor, _T("UNKNOWN"));
	}
	DEBUG_MESSAGE(_T("Device vendor: %s\n"), gInfo.Vendor);
	node = rootNode->FirstChild("DefaultProfile");
	ReadProfilePart2Data(node);

	return true;
}

void ReadProfiles()
{
	gInfo.Input.StereoActive = gInfo.EnableStereo;
	// Seed universal mono defaults FIRST so BaseProfile/CommunityProfile/
	// UserProfile entries can override on a per-game basis if any game
	// legitimately uses a universally-mono CRC for non-UI content.
	ApplyUniversalMonoDefaults();
	ReadProfilePart2Data(g_nodeSystemProfile);
	ReadProfilePart2Data(g_nodeCommunityProfile);
	ReadProfilePart2Data(g_nodeUserProfile);
	gInfo.Input.ShowFPS = gInfo.ShowFPS;
}

void ReadCurrentProfile( DWORD Vendor )
{
	s_presetLayers.clear();
	ReadConfig(Vendor);
	ReadProfiles();
	ApplyPresetLayers();
	// What Ctrl+F5 restores. A depth-assist result published before the reload is kept: the snapshot holds it to the
	// reloaded presets (AssistConvergence), and the backend's loop carries on from it.
	gInfo.Input.SnapshotLoadedValues();

	// 0.5.1: every wrapper (DX7/8/9/10/11, HD3D, OGL, NDM, VK) funnels
	// through ReadCurrentProfile, so this is the one spot where the
	// Vulkan implicit-layer auto-registration fires regardless of which
	// render API the user is playing right now. When any profile-matched
	// game runs, we write the HKCU implicit-layer value naming the
	// Vulkan layer JSON (searching sibling locations if the current
	// wrapper isn't the VK one itself). The user's next Vulkan-side game
	// then "just works" without a vulkan-1.dll proxy or cmd script.
	//
	// Idempotent: Ensure() is a fast registry-read no-op when the exact
	// path is already set. Safe: only runs after a real profile match,
	// never from a random Vulkan/DX app the wrapper happens to have
	// loaded into.
	if (gInfo.EnableAutoImplicitLayer &&
		(gInfo.bMatchedInBase || gInfo.bMatchedInUser))
	{
		EnsureVulkanImplicitLayerRegistered();
	}
}

void FreeProfiles()
{
	if (g_docSystemProfiles)
	{
		delete g_docSystemProfiles;
		g_docSystemProfiles = NULL;
	}
	g_nodeSystemProfile = NULL;
	if (g_docCommunityProfiles)
	{
		delete g_docCommunityProfiles;
		g_docCommunityProfiles = NULL;
	}
	g_nodeCommunityProfile = NULL;
	if (g_docUserProfiles)
	{
		delete g_docUserProfiles;
		g_docUserProfiles = NULL;
	}
	g_nodeUserProfile = NULL;
	if (g_docConfig)
	{
		delete g_docConfig;
		g_docConfig = NULL;
	}
	g_outputConfig = NULL;
	g_outputConfigXml.clear();
}

LocalizationData g_LocalData;

LocalizationData::LocalizationData()
: Text(LT_TotalStrings, std::wstring(L""))
{
}


bool GetConfigFullPath(TCHAR path[MAX_PATH])
{
	bool ret = true;

	// First check: next to the driver DLLs (portable/proxy deployment).
	// Prefer wiz3D_Config.xml, fall back to legacy Config.xml.
	_tcscpy_s(path, MAX_PATH, gInfo.DriverDirectory);
	PathAppend(path, TEXT("wiz3D_Config.xml"));
	if (PathFileExists(path))
		return ret;
	_tcscpy_s(path, MAX_PATH, gInfo.DriverDirectory);
	PathAppend(path, TEXT("Config.xml"));
	if (PathFileExists(path))
		return ret;

#ifndef FINAL_RELEASE
	// Dev check: parent directory (legacy dev layout)
	_tcscpy_s(path, MAX_PATH, gInfo.DriverDirectory);
	_tcscat(path, _T("\\.."));
	PathAppend(path, TEXT("wiz3D_Config.xml"));
	if (PathFileExists(path))
		return ret;
	_tcscpy_s(path, MAX_PATH, gInfo.DriverDirectory);
	_tcscat(path, _T("\\.."));
	PathAppend(path, TEXT("Config.xml"));
	if (PathFileExists(path))
		return ret;
#endif

	// Fallback: ProgramData shared directory.
	// Prefer wiz3D_Config.xml, fall back to legacy Config.xml.
	if (!iz3d::resources::GetAllUsersDirectory( path ))
		ret = false;
	PathAppend(path, _T("wiz3D_Config.xml"));
	if (PathFileExists(path))
		return ret;
	if (!iz3d::resources::GetAllUsersDirectory( path ))
		ret = false;
	PathAppend(path, _T("Config.xml"));
	return ret;
}

void LocalizationData::ReadLocalizationText()
{
	C_ASSERT(LT_TotalStrings == _countof(LOCALIZATION_TEXT_LIST));

	TCHAR	XMLFileName[MAX_PATH];

	if(!iz3d::resources::GetLanguageFilesPath(XMLFileName))
		return;

	_stprintf_s(XMLFileName + _tcslen(XMLFileName), _countof(XMLFileName) - _tcslen(XMLFileName), TEXT("\\%s.xml"), gInfo.Language);
	if(!PathFileExists(XMLFileName))
	{
		//--- select English file by default ---
		PathRemoveFileSpec(XMLFileName);
		PathAppend(XMLFileName, _T("English.xml"));
	}
	//--- read localization file ---
	CHAR XMLFileNameC[MAX_PATH];

	wcstombs(XMLFileNameC, XMLFileName, MAX_PATH);
	TiXmlDocument StringList(XMLFileNameC);
	if(StringList.LoadFile())
	{
		TiXmlHandle docHandle( &StringList );
		TiXmlElement* itemElement = docHandle.FirstChild("LanguagePack").FirstChild("Driver").FirstChild().Element();
		for( ; itemElement; itemElement = itemElement->NextSiblingElement())
		{
			const char* s = itemElement->GetText();
			if(s)
			{
				WCHAR textString[MAX_PATH];
				common::utils::UTF8ToUCS2(s, textString);
				for(int i=0; i< LT_TotalStrings; i++)
					if(stricmp(itemElement->Value(), LOCALIZATION_TEXT_LIST[i]) == 0)
						Text[i] = textString;
			}
		}
	}
}

void ReadShaderData( TiXmlElement* elem, int shaderType, float fMultiplier, float fConvergenceShift )
{
	const char* CRC = elem->Attribute("CRC");
	if (!CRC)
		return;

	DWORD dwValue = 0;
	sscanf_s(CRC, "0x%x", &dwValue);
	ShaderProfileData* pProfile;
	if (shaderType == 1) // VS
		pProfile = &g_ProfileData.VSCRCData[dwValue];
	else if (shaderType == 2) // PS
		pProfile = &g_ProfileData.PSCRCData[dwValue];
	else // GS
		pProfile = &g_ProfileData.GSCRCData[dwValue];

	pProfile->m_Multiplier = fMultiplier;
	pProfile->m_ConvergenceShift = fConvergenceShift;

	bool bModifyShader = false;
	if (shaderType == 1 && QueryBoolAsInt(elem, "Modify", &bModifyShader)==TIXML_SUCCESS)
		pProfile->m_bModifyShader = bModifyShader;

	float ZNear;
	if (shaderType == 1 && elem->QueryFloatAttribute("ZNear", &ZNear)==TIXML_SUCCESS)
	{
		pProfile->m_bModifyShader = true;
		pProfile->m_bAddZNearCheck = true;
		pProfile->m_ZNear = ZNear;
	}

	const char* ExtCRC = elem->Attribute("UseMatricesFrom");
	if (ExtCRC)
	{
		DWORD dwExtValue = 0;
		sscanf_s(ExtCRC, "0x%x", &dwExtValue);
		ShaderProfileDataMap::const_iterator it;
		if (shaderType == 1) // VS
		{
			it = g_ProfileData.VSCRCData.find(dwExtValue);
			if (it != g_ProfileData.VSCRCData.end())
				pProfile->m_pMatrices = it->second.m_pMatrices;
		}
		else if (shaderType == 2) // PS
		{
			it = g_ProfileData.PSCRCData.find(dwExtValue);
			if (it != g_ProfileData.PSCRCData.end())
				pProfile->m_pMatrices = it->second.m_pMatrices;
		}
		else // GS
		{
			it = g_ProfileData.GSCRCData.find(dwExtValue);
			if (it != g_ProfileData.GSCRCData.end())
				pProfile->m_pMatrices = it->second.m_pMatrices;
		}
		return;
	}

	for( TiXmlElement* vsElem = elem->FirstChildElement(); vsElem; vsElem = vsElem->NextSiblingElement() )
	{
		if ( strcmp( vsElem->Value(), "Matrices" ) == 0 )
		{
			ShaderMatrices* pMatrices = DNew ShaderMatrices;
			pProfile->m_pMatrices = pMatrices;

			int cnt = 0;
			vsElem->QueryIntAttribute("Count", &cnt);
			if (cnt > SHADER_MATRIX_SIZE)
			{
				cnt = SHADER_MATRIX_SIZE;
				DEBUG_MESSAGE(_T("WARNING: More matrices, more...\n"));
			}
			int i = 0;
			for( TiXmlElement* matrixElem = vsElem->FirstChildElement("Matrix"); matrixElem && i < cnt; matrixElem = matrixElem->NextSiblingElement("Matrix"), i++ )
			{
				TiXmlElement* el = matrixElem->FirstChildElement("Register");
				pMatrices->matrix[i].matrixRegister = 0;
				if (el)
					el->QueryIntAttribute("Value", (int*)&pMatrices->matrix[i].matrixRegister);
								
				pMatrices->matrix[i].constantBuffer = 0;
				el = matrixElem->FirstChildElement("ConstantBuffer");
				if (el)
					el->QueryIntAttribute("Value", (int*)&pMatrices->matrix[i].constantBuffer);
				pMatrices->matrix[i].matrixIsTransposed = false;
				el = matrixElem->FirstChildElement("IsTransposed");
				if (el)
					el->QueryIntAttribute("Value", (int*)&pMatrices->matrix[i].matrixIsTransposed);
				pMatrices->matrix[i].incorrectProjection = false;
				el = matrixElem->FirstChildElement("IncorrectProjection");
				if (el)
					el->QueryIntAttribute("Value", (int*)&pMatrices->matrix[i].incorrectProjection);
				pMatrices->matrix[i].inverse = false;
				el = matrixElem->FirstChildElement("Inverse");
				if (el)
					el->QueryIntAttribute("Value", (int*)&pMatrices->matrix[i].inverse);
			}
			pMatrices->matrixSize = i;
		}
		else if ( strcmp(vsElem->Value(), "ProjTransform") == 0 )
		{
			pProfile->m_PreTransformProjectionId = ++g_PreTransformProjectionId;
			
			FLOAT* m = pProfile->m_ProjTransform;
			const char* mtext = vsElem->GetText();
			sscanf_s(mtext, "%f %f %f %f\
							 %f %f %f %f\
							 %f %f %f %f\
							 %f %f %f %f",
							&m[0],  &m[1],  &m[2],  &m[3],
							&m[4],  &m[5],  &m[6],  &m[7],
							&m[8],  &m[9],  &m[10], &m[11],
							&m[12], &m[13], &m[14], &m[15]);
		}
	}
}
