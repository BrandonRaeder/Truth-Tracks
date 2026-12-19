// Original MIT. Dataset labels v1 (opt-in -TTLabels; see docs/DATASET_LABELS_V1.md).
// After a successful RGB export the same recorded clip is rendered a second time by MRQ with ONE temporal sample per
// frame at mid-exposure (t = frame/fps + exposure/2), no AA/DOF/motion blur, writing float32 EXR layers through three
// post-process materials (tools/author_label_materials_v1.py):
//   label_data : R = custom stencil (semantic class id | 128 if snow-covered geometry), G = scene depth (cm), B = custom depth (cm)
//   normal     : world normal + 1 (UE axes)
//   velocity   : 4 + screen-space velocity (current - previous, NDC units; camera motion included for static pixels)
//   (offsets: MRQ post-process outputs clamp negative values to 0)
// Every visible primitive is classified once (native structures (lane/ground vehicles,
// riders, humans, fleet, signal lamps) > component tag "tt_label:<class>" > ordered data rules on mesh/material/type/owner paths in data/labels/labels_v1.json
// > attach parent > "unclassified") and rendered into custom depth with that class as stencil. Instances of "thing"
// classes are exported as oriented boxes ("pieces", one per component instance) in the ENU frame: static pieces once,
// movable pieces at every label frame, so tools/labels_v1.py can assign per-pixel instance ids geometrically (the GPU
// stencil is 8 bit, and instanced meshes share one stencil per component). The RGB pass, its metadata and the stencil
// values it saw are unchanged: classification is applied after the RGB job and restored afterwards.
// v1.1 (truthtracks_labels_v1_1, superset of v1; -TTLabelsV1 renders plain v1):
//   glass      : material slots whose material chain matches data/labels/labels_v1.json "glass" are swapped, for the label
//                pass only, to /Game/Labels/M_TTLabel_GlassProxy (translucent, writes custom depth): the custom stencil
//                then carries the glass owner's class at the pane's depth while scene depth / normal / velocity keep the
//                first opaque surface behind it (custom depth < scene depth marks glass pixels; tools/labels_v1.py).
//                Nanite components with glass slots render their fallback mesh during the label pass.
//   surface    : post-process M_TTLabel_surface evaluates the weather decal functions (tools/author_weather_v1.py) per
//                pixel from scene depth: R wet (gloss decal opacity), G puddle, B = 2 * round(1000 slush) + snow cover
//   precipitation: triangles of procedural-mesh precipitation sprites (falling snow, spray, storm rain) per label frame,
//                ENU m + vertex alpha + UV, for per-pixel particle opacity (labels/precipitation_geometry/<frame>.f32)
#include "TruthSimulation.h"
#include "TruthDatasetRenderPass.h"
#include "TruthWeather.h"
#include "SceneView.h"
#include "EngineUtils.h"
#include "Engine/Engine.h"
#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "Engine/SkinnedAsset.h"
#include "Camera/CameraActor.h"
#include "Components/PrimitiveComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/SkinnedMeshComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "ProceduralMeshComponent.h"
#include "Materials/MaterialInstance.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "LevelSequence.h"
#include "MoviePipelineQueueEngineSubsystem.h"
#include "MoviePipelinePrimaryConfig.h"
#include "MoviePipelineOutputSetting.h"
#include "MoviePipelineCameraSetting.h"
#include "MoviePipelineAntiAliasingSetting.h"
#include "MoviePipelineGameOverrideSetting.h"
#include "UObject/UnrealType.h"
#include "TruthAtmosphereGameOverrides.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/SecureHash.h"
#include "Containers/Ticker.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Dom/JsonObject.h"
#include "UObject/StrongObjectPtr.h"
// shape labels v1 (TruthShapeLabelsMembers.inl)
#include "StaticMeshResources.h"
#include "TextureResource.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Serialization/JsonWriter.h"
#include "Policies/CondensedJsonPrintPolicy.h"

struct FTruthLabels {
    struct FClass {FString Name;int32 Id=0;FString Instance=TEXT("none");bool bBox=false;FVector BoxMin=FVector::ZeroVector,BoxMax=FVector::ZeroVector;};
    struct FRule {TMap<FString,TArray<FString>> Match;FString Class,Attr;bool bSnow=false;bool bInherit=false;FString Name;};
    struct FKnown {FString Class,Group,Parent,Attr;};
    struct FComp {
        TWeakObjectPtr<UPrimitiveComponent> C;int32 Class=0;bool bSnow=false;FString Rule,Group,Parent,Attr,Mesh,Materials,Type,Owner;
        bool bMovable=false,bSavedRender=false,bPieces=false;int32 SavedStencil=0;int32 Instances=1;FBox Local=FBox(ForceInit);
        bool bInstanceInfo=false;   // wildlife: per-instance track id + pose-dependent box from the runtime
        bool bIGroup=false;         // infrastructure v1: per-instance structure id in custom data float 7 (tag tt_igroup)
        int32 GlassSlots=0;bool bNaniteFallback=false;
    };
    struct FSwap {TWeakObjectPtr<UPrimitiveComponent> C;int32 Slot=0;TStrongObjectPtr<UMaterialInterface> M;};
    TArray<FClass> Classes;TMap<FString,int32> ByName;TArray<FRule> Rules;TMap<FString,FString> VehicleClasses;
    TArray<FComp> Comps;TMap<const UPrimitiveComponent*,FKnown> Known;
    TSet<const UPrimitiveComponent*> InstanceComps;TFunction<bool(const UPrimitiveComponent*,int32,FString&,FBox&)> InstanceInfo;
    FString Dir,RulesSha,Error;
    bool bRendering=false;int32 SavedSamples=1,LastFrame=-1,FramesRecorded=0;int64 StaticPieces=0,DynamicPieces=0;
    FMoviePipelineOutputData RgbResults;
    TUniquePtr<FArchive> SampleFile,DynamicFile,VehicleFile,SignalFile;
    TMap<int32,int64> ClassPixelsHint;
    // v1.1
    bool bV11=true;TArray<FString> GlassMatch,GlassNot;TArray<FSwap> Swaps;TArray<TWeakObjectPtr<UStaticMeshComponent>> NaniteOff;
    TStrongObjectPtr<UMaterialInterface> GlassProxy;TStrongObjectPtr<UMaterialInstanceDynamic> Surface;
    int32 GlassComponents=0,GlassSlots=0,PrecipFrames=0;int64 PrecipTriangles=0;

    static FVector Enu(const FVector& P){return FVector(P.X/100.,-P.Y/100.,P.Z/100.);}
    static FVector EnuDir(const FVector& D){return FVector(D.X,-D.Y,D.Z);}
    static void Write(FArchive* A,const FString& S){if(!A)return;FTCHARToUTF8 U(*S);A->Serialize((void*)U.Get(),U.Length());}

    bool Load() {
        const FString Path=FPaths::ProjectDir()/TEXT("data/labels/labels_v1.json");FString Text;
        if(!FFileHelper::LoadFileToString(Text,*Path)){Error=TEXT("missing data/labels/labels_v1.json");return false;}
        {FTCHARToUTF8 U(*Text);RulesSha=FSHA1::HashBuffer(U.Get(),U.Length()).ToString();}
        TSharedPtr<FJsonObject> Root;if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text),Root)||!Root){Error=TEXT("labels_v1.json parse");return false;}
        for(const auto& V:Root->GetArrayField(TEXT("classes"))) {
            const auto O=V->AsObject();FClass C;C.Name=O->GetStringField(TEXT("name"));C.Id=int32(O->GetNumberField(TEXT("id")));O->TryGetStringField(TEXT("instance"),C.Instance);
            const TArray<TSharedPtr<FJsonValue>>* B=nullptr;
            if(O->TryGetArrayField(TEXT("box_cm"),B)&&B->Num()==6){C.bBox=true;C.BoxMin=FVector((*B)[0]->AsNumber(),(*B)[1]->AsNumber(),(*B)[2]->AsNumber());C.BoxMax=FVector((*B)[3]->AsNumber(),(*B)[4]->AsNumber(),(*B)[5]->AsNumber());}
            if(C.Id<0||C.Id>127||ByName.Contains(C.Name)){Error=TEXT("class id/name invalid: ")+C.Name;return false;}
            ByName.Add(C.Name,Classes.Add(C));
        }
        for(const auto& V:Root->GetArrayField(TEXT("rules"))) {
            const auto O=V->AsObject();FRule R;R.Class=O->GetStringField(TEXT("class"));O->TryGetBoolField(TEXT("snow"),R.bSnow);O->TryGetBoolField(TEXT("inherit"),R.bInherit);O->TryGetStringField(TEXT("attr"),R.Attr);
            for(const TCHAR* Field:{TEXT("mesh"),TEXT("material"),TEXT("type"),TEXT("owner"),TEXT("name"),TEXT("not_material"),TEXT("not_mesh")}) {
                const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!O->TryGetArrayField(Field,A))continue;
                auto& L=R.Match.Add(Field);for(const auto& S:*A)L.Add(S->AsString().ToLower());
            }
            R.Name=FString::Printf(TEXT("rule%d:%s"),Rules.Num(),*R.Class);
            if(!R.bInherit&&!ByName.Contains(R.Class)){Error=TEXT("rule class unknown: ")+R.Class;return false;}
            Rules.Add(R);
        }
        const TSharedPtr<FJsonObject>* VC=nullptr;
        if(Root->TryGetObjectField(TEXT("vehicle_classes"),VC))for(const auto& P:(*VC)->Values)VehicleClasses.Add(FString(P.Key),P.Value->AsString());
        const TSharedPtr<FJsonObject>* Glass=nullptr;GlassMatch.Reset();GlassNot.Reset();
        if(Root->TryGetObjectField(TEXT("glass"),Glass))for(const TCHAR* Field:{TEXT("materials"),TEXT("not_materials")}){
            const TArray<TSharedPtr<FJsonValue>>* A=nullptr;if(!(*Glass)->TryGetArrayField(Field,A))continue;
            for(const auto& V:*A)(FCString::Strcmp(Field,TEXT("materials"))==0?GlassMatch:GlassNot).Add(V->AsString().ToLower());
        }
        for(const TCHAR* N:{TEXT("unclassified"),TEXT("car"),TEXT("person"),TEXT("rider"),TEXT("traffic_light"),TEXT("boat"),TEXT("aircraft"),TEXT("bicycle"),TEXT("motorcycle")})
            if(!ByName.Contains(N)){Error=FString(TEXT("required class missing: "))+N;return false;}
        return true;
    }
    int32 ClassId(const FString& Name) const {const int32* I=ByName.Find(Name);return I?Classes[*I].Id:Classes[ByName[TEXT("unclassified")]].Id;}
    const FClass* ClassById(int32 Id) const {for(const auto& C:Classes)if(C.Id==Id)return &C;return nullptr;}
    FString VehicleClass(const FString& Raw) const {const FString* F=VehicleClasses.Find(Raw);return F?*F:(ByName.Contains(Raw)?Raw:FString(TEXT("car")));}

    static FString MaterialChain(UPrimitiveComponent* C) {
        FString Out;
        for(int32 I=0;I<C->GetNumMaterials();++I) {
            UMaterialInterface* M=C->GetMaterial(I);int32 Depth=0;
            while(M&&Depth++<8){Out+=M->GetPathName()+TEXT("|");auto* MI=Cast<UMaterialInstance>(M);M=MI?MI->Parent.Get():nullptr;}
        }
        return Out;
    }
    static FString SlotChain(UPrimitiveComponent* C,int32 Slot) {
        FString Out;UMaterialInterface* M=C->GetMaterial(Slot);int32 Depth=0;
        while(M&&Depth++<8){Out+=M->GetPathName().ToLower()+TEXT("|");auto* MI=Cast<UMaterialInstance>(M);M=MI?MI->Parent.Get():nullptr;}
        return Out;
    }
    bool IsGlass(const FString& Chain) const {
        bool Any=false;for(const FString& S:GlassMatch)if(Chain.Contains(S)){Any=true;break;}
        if(!Any)return false;for(const FString& S:GlassNot)if(Chain.Contains(S))return false;return true;
    }
    static FString MeshPath(UPrimitiveComponent* C) {
        if(auto* S=Cast<UStaticMeshComponent>(C))return S->GetStaticMesh()?S->GetStaticMesh()->GetPathName():FString();
        if(auto* K=Cast<USkinnedMeshComponent>(C))return K->GetSkinnedAsset()?K->GetSkinnedAsset()->GetPathName():FString();
        return FString();
    }
    bool RuleMatches(const FRule& R,const FComp& C) const {
        for(const auto& P:R.Match) {
            const bool Negate=P.Key.StartsWith(TEXT("not_"));const FString Field=Negate?P.Key.RightChop(4):P.Key;
            const FString Subject=(Field==TEXT("mesh")?C.Mesh:Field==TEXT("material")?C.Materials:Field==TEXT("type")?C.Type:Field==TEXT("owner")?C.Owner:C.C.IsValid()?C.C->GetName():FString()).ToLower();
            bool Any=false;for(const FString& S:P.Value)if(Subject.Contains(S)){Any=true;break;}
            if(Any==Negate)return false;
        }
        return true;
    }

    // Native structures whose membership the label code knows exactly (no path heuristics).
    void CollectKnown(ATruthSimulation& S) {
        Known.Reset();
        auto Add=[&](UPrimitiveComponent* C,const FString& Class,const FString& Group,const FString& Parent=FString(),const FString& Attr=FString()){if(C&&!Known.Contains(C))Known.Add(C,{Class,Group,Parent,Attr});};
        for(int32 I=0;I<S.Targets.Num();++I) {
            const auto& T=S.Targets[I];const FString VC=T.bGroundAsset?VehicleClass(T.VehicleClass):FString(TEXT("car"));
            const FString Attr=FString::Printf(TEXT("model=%s;vehicle_class=%s"),*T.ModelId,*T.VehicleClass);
            if(T.RiderMesh)Add(T.RiderMesh,TEXT("rider"),T.Id+TEXT("/rider"),T.Id,TEXT("role=rider"));
            for(auto* P:T.Parts)if(P&&P->ComponentTags.Contains(FName(TEXT("tt_label:rider"))))Add(P,TEXT("rider"),T.Id+TEXT("/rider"),T.Id,TEXT("role=rider;part=helmet"));
            for(auto* P:T.Parts)Add(P,VC,T.Id,FString(),Attr);
            Add(T.Mesh,VC,T.Id,FString(),Attr);
            for(auto* W:T.Wheels)Add(W,VC,T.Id,FString(),Attr+TEXT(";part=wheel"));
            for(auto* W:T.Calipers)Add(W,VC,T.Id,FString(),Attr+TEXT(";part=caliper"));
            for(const auto& W:T.GroundWheels)Add(W.Mesh,VC,T.Id,FString(),Attr+TEXT(";part=wheel"));
        }
        for(const auto& R:S.RiderAttachments) {
            const bool Bike=R.Bicycle.IsValid();const FString VC=Bike?FString(TEXT("bicycle")):FString(TEXT("motorcycle"));
            Add(R.Mesh,VC,R.TargetId,FString(),TEXT("model=")+R.ModelId);
            if(Bike)for(const auto& P:R.Bicycle->Parts)Add(P.Value.Mesh,VC,R.TargetId,FString(),TEXT("part=")+P.Key);
            if(S.Humans.IsValidIndex(R.HumanIndex)){const auto& H=S.Humans[R.HumanIndex];Add(H.Mesh,TEXT("rider"),H.Id,R.TargetId,TEXT("role=rider"));Add(H.SkeletalMesh,TEXT("rider"),H.Id,R.TargetId,TEXT("role=rider"));}
        }
        for(const auto& H:S.Humans){const FString C=H.RiderIndex!=INDEX_NONE?TEXT("rider"):TEXT("person");Add(H.Mesh,C,H.Id);Add(H.SkeletalMesh,C,H.Id);}
        {TArray<FTruthWildlifeLabel> Wl;S.WildlifeLabelComponents(Wl);InstanceComps.Reset();   // wildlife v1: class per model component, ids per instance
         for(const auto& W:Wl){Add(W.Component,W.Class,FString(),FString(),W.Attr);InstanceComps.Add(W.Component);}}
        for(const auto& F:S.FleetTargets) {
            const FString C=F.Class.Contains(TEXT("air"))||F.Class.Contains(TEXT("heli"))||F.Class.Contains(TEXT("plane"))?TEXT("aircraft"):TEXT("boat");
            Add(F.Root,C,F.Id,FString(),TEXT("model=")+F.ModelId);for(auto* P:F.Parts)Add(P,C,F.Id);for(const auto& R:F.Rotors)Add(R.Mesh,C,F.Id,FString(),TEXT("part=rotor"));
        }
    }
    // Signal lamp components carry their group's lamp material: group index + aspect (0 red, 1 amber, 2 green).
    FString SignalLamp(ATruthSimulation& S,UPrimitiveComponent* C) const {
        if(S.LaneSignalMaterials.IsEmpty()||C->GetNumMaterials()<1)return FString();
        UMaterialInterface* M=C->GetMaterial(0);
        for(int32 G=0;G<S.LaneSignalGroups.Num();++G)for(int32 L=0;L<3;++L) {
            const int32 Index=S.LaneSignalGroups[G].Lamps[L];
            if(S.LaneSignalMaterials.IsValidIndex(Index)&&S.LaneSignalMaterials[Index]==M)return FString::Printf(TEXT("signal_group=%d;aspect=%d"),G,L);
        }
        return FString();
    }

    void Classify(ATruthSimulation& S) {
        Comps.Reset();CollectKnown(S);
        TMap<const UPrimitiveComponent*,int32> Index;
        for(TActorIterator<AActor> It(S.GetWorld());It;++It) {
            TArray<UPrimitiveComponent*> List;It->GetComponents<UPrimitiveComponent>(List);
            for(UPrimitiveComponent* C:List) {
                if(!C||!C->IsRegistered()||!C->IsVisible()||C->bHiddenInGame||!C->bRenderInMainPass||(!C->SceneProxy&&!C->IsA<UInstancedStaticMeshComponent>()))continue;
                FComp R;R.C=C;R.Mesh=MeshPath(C);R.Materials=MaterialChain(C);R.Type=C->GetClass()->GetName();R.Owner=It->GetClass()->GetName();
                R.bMovable=C->Mobility==EComponentMobility::Movable;R.bSavedRender=C->bRenderCustomDepth;R.SavedStencil=C->CustomDepthStencilValue;
                if(auto* I=Cast<UInstancedStaticMeshComponent>(C)){R.Instances=I->GetInstanceCount();if(I->GetStaticMesh())R.Local=I->GetStaticMesh()->GetBounds().GetBox();}
                else {const FBoxSphereBounds B=C->CalcBounds(FTransform::Identity);R.Local=B.GetBox();}
                FString Tag;for(const FName& T:C->ComponentTags){const FString X=T.ToString();if(X.StartsWith(TEXT("tt_label:")))Tag=X.RightChop(9);
                    else if(X.StartsWith(TEXT("tt_group:")))R.Group=X.RightChop(9);else if(X==TEXT("tt_igroup"))R.bIGroup=true;}
                FString Cls;
                if(const FKnown* K=Known.Find(C)){Cls=K->Class;R.Group=K->Group;R.Parent=K->Parent;R.Attr=K->Attr;R.Rule=TEXT("native");R.bInstanceInfo=InstanceComps.Contains(C);}
                else if(!Tag.IsEmpty()){Cls=Tag;R.Rule=TEXT("tag");}
                else {
                    const FString Lamp=SignalLamp(S,C);
                    if(!Lamp.IsEmpty()){Cls=TEXT("traffic_light");R.Attr=Lamp;R.Rule=TEXT("native_signal_lamp");}
                }
                if(Cls.IsEmpty())for(const FRule& Rule:Rules)if(RuleMatches(Rule,R)) {
                    R.bSnow=Rule.bSnow;R.Rule=Rule.Name;if(!Rule.Attr.IsEmpty())R.Attr+=(R.Attr.IsEmpty()?TEXT(""):TEXT(";"))+Rule.Attr;if(!Rule.bInherit){Cls=Rule.Class;break;}
                    Cls=TEXT("@inherit");break;
                }
                if(Cls==TEXT("@inherit")||Cls.IsEmpty()) {   // attach parent (vehicle snow caps, parts parented to a known component)
                    FString Parent;const FKnown* PK=nullptr;
                    for(USceneComponent* P=C->GetAttachParent();P&&!PK;P=P->GetAttachParent())PK=Known.Find(Cast<UPrimitiveComponent>(P));
                    if(PK){Cls=PK->Class;R.Group=PK->Group;R.Parent=PK->Parent;R.Rule+=TEXT("+attach_parent");}
                    else if(Cls==TEXT("@inherit")){Cls=TEXT("snow_cover");}
                    else {Cls=TEXT("unclassified");R.Rule=TEXT("fallback");}
                }
                if(!ByName.Contains(Cls)){R.Attr+=TEXT(";unknown_class=")+Cls;Cls=TEXT("unclassified");}
                R.Class=ClassId(Cls);R.bPieces=Classes[ByName[Cls]].Instance==TEXT("pieces");
                if(bV11&&Cls!=TEXT("precipitation")&&!R.bSnow)for(int32 I=0;I<C->GetNumMaterials();++I)if(IsGlass(SlotChain(C,I)))++R.GlassSlots;
                Index.Add(C,Comps.Add(R));
            }
        }
    }
    void Apply() {
        for(auto& R:Comps)if(auto* C=R.C.Get()) {
            C->SetRenderCustomDepth(true);C->SetCustomDepthStencilWriteMask(ERendererStencilMask::ERSM_Default);
            C->SetCustomDepthStencilValue(R.Class|(R.bSnow?128:0));
        }
    }
    void Restore() {
        for(auto& R:Comps)if(auto* C=R.C.Get()){C->SetRenderCustomDepth(R.bSavedRender);C->SetCustomDepthStencilValue(R.SavedStencil);}
        for(auto& W:Swaps)if(auto* C=W.C.Get())C->SetMaterial(W.Slot,W.M.Get());
        Swaps.Reset();
        for(auto& S:NaniteOff)if(auto* C=S.Get())C->SetForceDisableNanite(false);
        NaniteOff.Reset();
    }
    // v1.1 glass: label pass only (restored with the stencils).
    void ApplyGlass() {
        GlassComponents=GlassSlots=0;if(!GlassProxy)return;
        for(auto& R:Comps) {
            auto* C=R.C.Get();if(!C||R.GlassSlots<=0)continue;
            if(auto* S=Cast<UStaticMeshComponent>(C))if(S->HasValidNaniteData()&&!S->IsForceDisableNanite()&&!S->IsDisallowNanite()){S->SetForceDisableNanite(true);NaniteOff.Add(S);R.bNaniteFallback=true;}
            for(int32 I=0;I<C->GetNumMaterials();++I)if(IsGlass(SlotChain(C,I))){
                FSwap W;W.C=C;W.Slot=I;W.M.Reset(C->GetMaterial(I));Swaps.Add(MoveTemp(W));C->SetMaterial(I,GlassProxy.Get());++GlassSlots;}
            ++GlassComponents;
        }
    }
    // v1.1 precipitation sprites (procedural meshes of the precipitation class): triangle vertices in ENU m, vertex alpha,
    // UV, disc flag (1 = soft-disc sprite material, M_WeatherFlakeV1), as little-endian float32 x 7 per vertex.
    void WritePrecipitation(int32 Frame) {
        TArray<float> Buf;const int32 Precip=ClassId(TEXT("precipitation"));
        for(const auto& R:Comps) {
            if(R.Class!=Precip)continue;auto* P=Cast<UProceduralMeshComponent>(R.C.Get());if(!P||!P->IsVisible())continue;
            const FTransform X=P->GetComponentTransform();const float Disc=R.Materials.Contains(TEXT("WeatherFlake"))?1.f:0.f;
            for(int32 S=0;S<P->GetNumSections();++S) {
                const FProcMeshSection* Sec=P->GetProcMeshSection(S);if(!Sec||!Sec->bSectionVisible)continue;
                const auto& Ib=Sec->ProcIndexBuffer;const auto& Vb=Sec->ProcVertexBuffer;
                for(int32 K=0;K+2<Ib.Num();K+=3){
                    for(int32 J=0;J<3;++J){const auto& V=Vb[Ib[K+J]];const FVector E=Enu(X.TransformPosition(FVector(V.Position)));
                        Buf.Append({float(E.X),float(E.Y),float(E.Z),V.Color.A/255.f,float(V.UV0.X),float(V.UV0.Y),Disc});}
                    ++PrecipTriangles;}
            }
        }
        const FString Path=Dir/TEXT("precipitation_geometry")/FString::Printf(TEXT("%06d.f32"),Frame);
        TArray<uint8> Bytes;Bytes.Append(reinterpret_cast<const uint8*>(Buf.GetData()),Buf.Num()*sizeof(float));
        if(FFileHelper::SaveArrayToFile(Bytes,*Path))++PrecipFrames;
    }
    // One oriented box per instance; class-level box_cm replaces the mesh bounds (e.g. vertex-animated people).
    int64 WritePieces(FArchive* A,int32 Frame,bool Movable) {
        int64 N=0;FString Text;
        auto Emit=[&](int32 CI,int32 Inst,const FTransform& X,const FBox& B,const FComp& R,const FString* Group=nullptr) {
            const FVector Ext=B.GetExtent()*X.GetScale3D().GetAbs();if(Ext.GetMax()<.5||X.GetLocation().Z<-1e6)return;   // hidden pool slots
            const FVector Ctr=Enu(X.TransformPosition(B.GetCenter()));
            const FVector Ax=EnuDir(X.GetUnitAxis(EAxis::X)),Ay=EnuDir(X.GetUnitAxis(EAxis::Y)),Az=EnuDir(X.GetUnitAxis(EAxis::Z));
            Text+=FString::Printf(TEXT("%d,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f\n"),Frame,CI,Inst,R.Class,Group?**Group:*R.Group,
                Ctr.X,Ctr.Y,Ctr.Z,Ax.X,Ax.Y,Ax.Z,Ay.X,Ay.Y,Ay.Z,Az.X,Az.Y,Az.Z,Ext.X/100,Ext.Y/100,Ext.Z/100);++N;
            if(Text.Len()>(1<<20)){Write(A,Text);Text.Reset();}
        };
        for(int32 CI=0;CI<Comps.Num();++CI) {
            const FComp& R=Comps[CI];auto* C=R.C.Get();if(!C||!R.bPieces||R.bMovable!=Movable)continue;
            const FClass* K=ClassById(R.Class);FBox B=R.Local;if(K&&K->bBox)B=FBox(K->BoxMin,K->BoxMax);
            if(auto* I=Cast<UInstancedStaticMeshComponent>(C)) {
                for(int32 J=0;J<I->GetInstanceCount();++J){FTransform X;if(!I->GetInstanceTransform(J,X,true))continue;
                    if(R.bInstanceInfo&&InstanceInfo){FString Gi;FBox Bi(ForceInit);if(InstanceInfo(C,J,Gi,Bi))Emit(CI,J,X,Bi,R,&Gi);continue;}   // wildlife: pose box + track id
                    if(R.bIGroup){const int32 NC=I->NumCustomDataFloats;const int32 Ix=J*NC+7;   // infrastructure v1: structure id
                        const float Gf=NC>7&&I->PerInstanceSMCustomData.IsValidIndex(Ix)?I->PerInstanceSMCustomData[Ix]:0.f;
                        if(Gf>.5f){const FString Gi=FString::Printf(TEXT("infra_%d"),FMath::RoundToInt(Gf));Emit(CI,J,X,B,R,&Gi);continue;}}
                    Emit(CI,J,X,B,R);}
            } else if(B.IsValid) Emit(CI,-1,C->GetComponentTransform(),B,R);
        }
        Write(A,Text);return N;
    }
    TSharedPtr<FJsonObject> Inventory() const {
        auto Root=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> List;TMap<FString,int32> PerClass,Unclassified;
        for(int32 I=0;I<Comps.Num();++I) {
            const auto& R=Comps[I];auto O=MakeShared<FJsonObject>();
            O->SetNumberField(TEXT("index"),I);O->SetStringField(TEXT("name"),R.C.IsValid()?R.C->GetName():FString());O->SetStringField(TEXT("type"),R.Type);O->SetStringField(TEXT("owner"),R.Owner);
            O->SetStringField(TEXT("mesh"),R.Mesh);O->SetStringField(TEXT("materials"),R.Materials.Left(600));
            const FClass* K=ClassById(R.Class);O->SetStringField(TEXT("class"),K?K->Name:FString());O->SetNumberField(TEXT("class_id"),R.Class);O->SetBoolField(TEXT("snow"),R.bSnow);
            O->SetNumberField(TEXT("stencil"),R.Class|(R.bSnow?128:0));O->SetStringField(TEXT("rule"),R.Rule);O->SetStringField(TEXT("group"),R.Group);O->SetStringField(TEXT("parent"),R.Parent);O->SetStringField(TEXT("attr"),R.Attr);
            O->SetBoolField(TEXT("movable"),R.bMovable);O->SetBoolField(TEXT("pieces"),R.bPieces);O->SetNumberField(TEXT("instances"),R.Instances);
            O->SetNumberField(TEXT("glass_slots"),R.GlassSlots);O->SetBoolField(TEXT("glass_nanite_fallback"),R.bNaniteFallback);
            O->SetNumberField(TEXT("rgb_stencil"),R.SavedStencil);O->SetBoolField(TEXT("rgb_custom_depth"),R.bSavedRender);
            List.Add(MakeShared<FJsonValueObject>(O));
            PerClass.FindOrAdd(K?K->Name:FString())+=1;if(K&&K->Name==TEXT("unclassified"))Unclassified.FindOrAdd(R.Type+TEXT(" ")+R.Mesh+TEXT(" ")+R.Materials.Left(160))+=1;
        }
        Root->SetArrayField(TEXT("components"),List);
        auto Counts=MakeShared<FJsonObject>();for(const auto& P:PerClass)Counts->SetNumberField(P.Key,P.Value);Root->SetObjectField(TEXT("components_per_class"),Counts);
        auto Un=MakeShared<FJsonObject>();for(const auto& P:Unclassified)Un->SetNumberField(P.Key,P.Value);Root->SetObjectField(TEXT("unclassified"),Un);
        return Root;
    }
#include "TruthShapeLabelsMembers.inl"   // shape labels v1: meshes + radar line of sight
};

namespace {
bool SaveLabelJson(const TSharedPtr<FJsonObject>& Object,const FString& Path) {
    FString Text;FJsonSerializer::Serialize(Object.ToSharedRef(),TJsonWriterFactory<>::Create(&Text));
    return FFileHelper::SaveStringToFile(Text,*Path,FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM);
}
}

bool ATruthSimulation::StartLabelRender() {
    auto* Subsystem=GEngine->GetEngineSubsystem<UMoviePipelineQueueEngineSubsystem>();
    if(!Labels||!Subsystem||Subsystem->IsRendering()||!DatasetSequence)return false;
    FTruthLabels& L=*Labels;
    if(!L.Load()){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LABELS_INVALID %s"),*L.Error);return false;}
    L.Dir=RunDirectory/TEXT("labels");IFileManager::Get().MakeDirectory(*L.Dir,true);
    L.bV11=!FParse::Param(FCommandLine::Get(),TEXT("TTLabelsV1"));
    if(L.bV11) {
        L.GlassProxy.Reset(LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Labels/M_TTLabel_GlassProxy.M_TTLabel_GlassProxy")));
        if(!L.GlassProxy){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LABELS_MATERIAL_MISSING /Game/Labels/M_TTLabel_GlassProxy"));return false;}
        if(WeatherEffects) {
            auto* Base=LoadObject<UMaterialInterface>(nullptr,TEXT("/Game/Labels/M_TTLabel_surface.M_TTLabel_surface"));
            if(!Base){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LABELS_MATERIAL_MISSING /Game/Labels/M_TTLabel_surface"));return false;}
            L.Surface.Reset(UMaterialInstanceDynamic::Create(Base,this));WeatherEffects->BindSurfaceLabel(L.Surface.Get());
        }
        IFileManager::Get().MakeDirectory(*(L.Dir/TEXT("precipitation_geometry")),true);
    }
    L.InstanceInfo=[this](const UPrimitiveComponent* C,int32 I,FString& G,FBox& B){return WildlifeInstanceLabel(C,I,G,B);};
    L.Classify(*this);L.Apply();L.ApplyGlass();
    if(!SaveLabelJson(L.Inventory(),L.Dir/TEXT("components.json")))return false;
    if(!L.WriteShapeMeshes())UE_LOG(LogTemp,Warning,TEXT("TRUTHTRACKS_SHAPES_MESHES_INCOMPLETE"));   // shape labels v1
    if(!L.InitRadarView(*this)){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_RADAR_VIEW_INVALID %s"),*L.RadarError);return false;}
    {   // static pieces: once (these components never move during the clip)
        TUniquePtr<FArchive> A(IFileManager::Get().CreateFileWriter(*(L.Dir/TEXT("pieces_static.csv"))));if(!A)return false;
        FTruthLabels::Write(A.Get(),TEXT("frame,component,instance,class_id,group,center_e_m,center_n_m,center_u_m,ax_e,ax_n,ax_u,ay_e,ay_n,ay_u,az_e,az_n,az_u,half_x_m,half_y_m,half_z_m\n"));
        L.StaticPieces=L.WritePieces(A.Get(),-1,false);A->Flush();if(A->IsError())return false;
    }
    auto Open=[&](TUniquePtr<FArchive>& F,const TCHAR* Name,const FString& Header){F.Reset(IFileManager::Get().CreateFileWriter(*(L.Dir/Name)));if(F)FTruthLabels::Write(F.Get(),Header);return F.IsValid();};
    FString H=TEXT("frame,time_s,engine_sequence_time_s,fx,fy,cx,cy,camera_east_m,camera_north_m,camera_up_m");for(int R=0;R<3;++R)for(int C=0;C<4;++C)H+=FString::Printf(TEXT(",world_to_camera_%d%d"),R,C);
    H+=TEXT(",sun_altitude_deg,exposure_s,iso,f_number\n");
    if(!Open(L.SampleFile,TEXT("label_samples.csv"),H)||
       !Open(L.DynamicFile,TEXT("pieces_dynamic.csv"),TEXT("frame,component,instance,class_id,group,center_e_m,center_n_m,center_u_m,ax_e,ax_n,ax_u,ay_e,ay_n,ay_u,az_e,az_n,az_u,half_x_m,half_y_m,half_z_m\n"))||
       !Open(L.VehicleFile,TEXT("vehicle_states.csv"),TEXT("frame,time_s,target_id,model_id,vehicle_class,active,parked,speed_mps,brake,head_level,tail_level,indicator_left,indicator_right,indicator_lamp_lit,hazard,reverse,rider\n"))||
       !Open(L.SignalFile,TEXT("signal_states.csv"),TEXT("frame,time_s,signal_group,state_code,state\n")))return false;
    L.SavedSamples=ImageTemporalSamples;ImageTemporalSamples=1;L.bRendering=true;L.LastFrame=-1;L.FramesRecorded=0;DatasetPreviousCameraTimeS=0;
    auto* Job=Subsystem->AllocateJob(DatasetSequence);Job->Map=FSoftObjectPath(GetWorld());Job->JobName=TEXT("TruthTracksLabels");auto* Config=Job->GetConfiguration();
    auto* BaseGame=Cast<UMoviePipelineGameOverrideSetting>(Config->FindOrAddSettingByClass(UMoviePipelineGameOverrideSetting::StaticClass()));BaseGame->SetIsEnabled(false);
    auto* Game=Cast<UTruthAtmosphereGameOverrides>(Config->FindOrAddSettingByClass(UTruthAtmosphereGameOverrides::StaticClass()));Game->Simulation=this;Game->bUseLODZero=false;
    auto* Output=Cast<UMoviePipelineOutputSetting>(Config->FindOrAddSettingByClass(UMoviePipelineOutputSetting::StaticClass()));
    Output->OutputDirectory.Path=FPaths::ConvertRelativePathToFull(L.Dir/TEXT("raw"));Output->OutputResolution=FIntPoint(ImageWidth,ImageHeight);
    Output->FileNameFormat=TEXT("{render_pass}/{frame_number}");Output->ZeroPadFrameNumbers=6;Output->bUseCustomFrameRate=true;Output->OutputFrameRate=FFrameRate(ImageFps,1);Output->bOverrideExistingOutput=false;
    auto* Pass=Cast<UTruthDatasetRenderPass>(Config->FindOrAddSettingByClass(UTruthDatasetRenderPass::StaticClass()));Pass->Simulation=this;Pass->bStableSampling=true;Pass->bDisableMultisampleEffects=true;Pass->bLabelPass=true;
    Pass->AdditionalPostProcessMaterials.Reset();
    for(const TCHAR* Name:{TEXT("label_data"),TEXT("normal"),TEXT("velocity")}) {
        FMoviePipelinePostProcessPass P;P.bEnabled=true;P.Name=Name;P.bHighPrecisionOutput=true;P.bUseLosslessCompression=true;
        const FString Asset=FString(TEXT("/Game/Labels/M_TTLabel_"))+Name;P.Material=TSoftObjectPtr<UMaterialInterface>(FSoftObjectPath(Asset+TEXT(".M_TTLabel_")+Name));
        if(!P.Material.LoadSynchronous()){UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LABELS_MATERIAL_MISSING %s"),*Asset);return false;}
        Pass->AdditionalPostProcessMaterials.Add(P);
    }
    if(L.Surface) {   // v1.1 weather surface masks (dynamic instance: scenario amounts + surface mask textures)
        FMoviePipelinePostProcessPass P;P.bEnabled=true;P.Name=TEXT("surface");P.bHighPrecisionOutput=true;P.bUseLosslessCompression=true;
        P.Material=TSoftObjectPtr<UMaterialInterface>(L.Surface.Get());Pass->AdditionalPostProcessMaterials.Add(P);
    }
    {   // EXR writer by reflection (its header needs the Imath include path): uncompressed, one file per layer
        UClass* ExrClass=FindObject<UClass>(nullptr,TEXT("/Script/MovieRenderPipelineRenderPasses.MoviePipelineImageSequenceOutput_EXR"));
        UMoviePipelineSetting* Exr=ExrClass?Config->FindOrAddSettingByClass(ExrClass):nullptr;if(!Exr)return false;
        if(auto* P=CastField<FEnumProperty>(ExrClass->FindPropertyByName(TEXT("Compression"))))P->GetUnderlyingProperty()->SetIntPropertyValue(P->ContainerPtrToValuePtr<void>(Exr),int64(0));
        else if(auto* B=CastField<FByteProperty>(ExrClass->FindPropertyByName(TEXT("Compression"))))B->SetPropertyValue_InContainer(Exr,0);
        else return false;
        if(auto* M=CastField<FBoolProperty>(ExrClass->FindPropertyByName(TEXT("bMultilayer"))))M->SetPropertyValue_InContainer(Exr,false);else return false;
    }
    auto* AA=Cast<UMoviePipelineAntiAliasingSetting>(Config->FindOrAddSettingByClass(UMoviePipelineAntiAliasingSetting::StaticClass()));
    AA->SpatialSampleCount=1;AA->TemporalSampleCount=1;AA->bOverrideAntiAliasing=true;AA->AntiAliasingMethod=AAM_None;AA->EngineWarmUpCount=8;AA->RenderWarmUpCount=8;AA->bRenderWarmUpFrames=true;AA->bUseCameraCutForWarmUp=false;
    auto* Camera=Cast<UMoviePipelineCameraSetting>(Config->FindOrAddSettingByClass(UMoviePipelineCameraSetting::StaticClass()));Camera->ShutterTiming=EMoviePipelineShutterTiming::FrameOpen;
    SetDatasetTimeS(0);
    Subsystem->OnRenderFinished.AddDynamic(this,&ATruthSimulation::OnDatasetRenderFinished);Subsystem->RenderJob(Job);
    int32 Unclassified=0;for(const auto& R:L.Comps)Unclassified+=R.Class==L.ClassId(TEXT("unclassified"));
    int32 NaniteFallback=0;for(const auto& R:L.Comps)NaniteFallback+=R.bNaniteFallback?1:0;
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LABELS_STARTED components=%d unclassified=%d static_pieces=%lld v1_1=%d glass_components=%d glass_slots=%d glass_nanite_fallback=%d surface=%d"),
        L.Comps.Num(),Unclassified,L.StaticPieces,L.bV11?1:0,L.GlassComponents,L.GlassSlots,NaniteFallback,L.Surface?1:0);
    SetStatus(TEXT("Rendering dataset labels (semantic stencil, depth, normals, velocity) at mid-exposure."));
    return true;
}

void ATruthSimulation::RecordLabelSample(const FMoviePipelineRenderPassMetrics& State,const FSceneView& View) {
    if(!Labels||!Labels->bRendering)return;FTruthLabels& L=*Labels;
    const int32 LabelFrame=State.OutputState.OutputFrameNumber;
    if(LabelFrame<0||LabelFrame>=FMath::CeilToInt(DurationS*ImageFps-1e-8)||LabelFrame==L.LastFrame)return;
    L.LastFrame=LabelFrame;++L.FramesRecorded;
    const auto P=View.ViewMatrices.GetViewToClip();const auto Origin=View.ViewMatrices.GetViewOrigin()/100;
    const double W=View.UnscaledViewRect.Width(),H=View.UnscaledViewRect.Height();
    FString Line=FString::Printf(TEXT("%d,%.12f,%.12f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f"),LabelFrame,DatasetTimeS,DatasetSequenceTimeS,P.M[0][0]*W*.5,P.M[1][1]*H*.5,(P.M[2][0]+1)*W*.5-.5,(1-P.M[2][1])*H*.5-.5,Origin.X,-Origin.Y,Origin.Z);
    const auto V=View.ViewMatrices.GetWorldToView();
    for(int Row=0;Row<3;++Row){const double Sign=Row==1?-1:1;Line+=FString::Printf(TEXT(",%.12f,%.12f,%.12f,%.12f"),Sign*V.M[0][Row],-Sign*V.M[1][Row],Sign*V.M[2][Row],Sign*V.M[3][Row]/100);}
    Line+=FString::Printf(TEXT(",%.6f,%.9f,%.3f,%.3f\n"),LastSunAltitudeDeg,ExposureS,CameraIso,Aperture);
    FTruthLabels::Write(L.SampleFile.Get(),Line);
    L.DynamicPieces+=L.WritePieces(L.DynamicFile.Get(),LabelFrame,true);
    if(L.bV11)L.WritePrecipitation(LabelFrame);
    L.CaptureRadarView(*this,LabelFrame);   // shape labels v1 (opt-in radar line of sight)
    FString Veh;
    for(int32 I=0;I<Targets.Num();++I) {
        const auto& T=Targets[I];bool Active=true;FTruthLampState S;
        if(bLaneTraffic&&T.bGroundAsset&&I<int32(TrafficVehicles.size())&&TrafficVehicles[I].path<TrafficPaths.size())S=LaneLampStateAt(T,TrafficPaths[TrafficVehicles[I].path],DatasetTimeS);
        else S.bActive=T.Mesh&&T.Mesh->IsVisible();
        Active=S.bActive;const double Lit=S.bParked?0.:S.Night;
        Veh+=FString::Printf(TEXT("%d,%.9f,%s,%s,%s,%d,%d,%.4f,%d,%.4f,%.4f,%d,%d,%d,%d,%d,%d\n"),LabelFrame,DatasetTimeS,*T.Id,*T.ModelId,*T.VehicleClass,Active?1:0,S.bParked?1:0,S.Speed,
            S.bBrake?1:0,Lit,FMath::Max(Lit,S.bBrake?1.:0.),S.bIndicatorLeft?1:0,S.bIndicatorRight?1:0,S.bFlashOn?1:0,S.bHazard?1:0,S.bReverse?1:0,T.RiderMesh?1:0);
    }
    FTruthLabels::Write(L.VehicleFile.Get(),Veh);
    FString Sig;static const TCHAR* Names[3]={TEXT("red"),TEXT("amber"),TEXT("green")};
    for(int32 G=0;G<LaneSignalGroups.Num();++G) {
        const auto& Gr=LaneSignalGroups[G];int32 Code=0;for(int32 I=0;I<Gr.Times.Num();++I){if(Gr.Times[I]<=DatasetTimeS+1e-9)Code=Gr.Codes[I];else break;}
        Sig+=FString::Printf(TEXT("%d,%.9f,%d,%d,%s\n"),LabelFrame,DatasetTimeS,G,Code,Code>=0&&Code<3?Names[Code]:TEXT("other"));
    }
    FTruthLabels::Write(L.SignalFile.Get(),Sig);
    for(auto* F:{L.SampleFile.Get(),L.DynamicFile.Get(),L.VehicleFile.Get(),L.SignalFile.Get()})bDatasetWriteError|=!F||F->IsError();
}

bool ATruthSimulation::FinishLabelRender(const FMoviePipelineOutputData& Results) {
    if(!Labels)return false;FTruthLabels& L=*Labels;
    L.bRendering=false;ImageTemporalSamples=L.SavedSamples;
    bool Ok=Results.bSuccess;
    for(auto* F:{&L.SampleFile,&L.DynamicFile,&L.VehicleFile,&L.SignalFile})if(F->IsValid()){(*F)->Flush();Ok&=!(*F)->IsError();F->Reset();}
    L.Restore();
    TMap<FString,int32> PerPass;
    for(const auto& Shot:Results.ShotData)for(const auto& Pass:Shot.RenderPassData)for(const FString& Path:Pass.Value.FilePaths){PerPass.FindOrAdd(Pass.Key.Name)+=1;Ok&=IFileManager::Get().FileSize(*Path)>0;}
    const int32 Expected=FMath::CeilToInt(DurationS*ImageFps-1e-8);
    Ok&=L.FramesRecorded==Expected;
    auto M=MakeShared<FJsonObject>();
    M->SetStringField(TEXT("format"),L.bV11?TEXT("truthtracks_labels_v1_1"):TEXT("truthtracks_labels_v1"));
    if(L.bV11) {
        M->SetStringField(TEXT("compatible_with"),TEXT("truthtracks_labels_v1"));
        auto G=MakeShared<FJsonObject>();G->SetNumberField(TEXT("components"),L.GlassComponents);G->SetNumberField(TEXT("slots"),L.GlassSlots);
        int32 NF=0;for(const auto& R:L.Comps)NF+=R.bNaniteFallback?1:0;G->SetNumberField(TEXT("nanite_fallback_components"),NF);
        TArray<TSharedPtr<FJsonValue>> Match;for(const FString& S:L.GlassMatch)Match.Add(MakeShared<FJsonValueString>(S));G->SetArrayField(TEXT("material_match"),Match);
        G->SetStringField(TEXT("method"),TEXT("glass slots swapped to a translucent custom-depth proxy for the label pass: custom depth < scene depth marks glass; stencil = glass owner class"));
        M->SetObjectField(TEXT("glass"),G);M->SetBoolField(TEXT("surface_layer"),L.Surface.IsValid());
        auto Pr=MakeShared<FJsonObject>();Pr->SetNumberField(TEXT("frames"),L.PrecipFrames);Pr->SetNumberField(TEXT("triangles"),double(L.PrecipTriangles));
        Pr->SetStringField(TEXT("layout"),TEXT("precipitation_geometry/<frame>.f32: float32 x 7 per triangle vertex (east_m, north_m, up_m, vertex alpha, u, v, disc sprite flag)"));
        M->SetObjectField(TEXT("precipitation_geometry"),Pr);
    }M->SetStringField(TEXT("status"),Ok?TEXT("complete"):TEXT("render_error"));
    M->SetStringField(TEXT("rules_file"),TEXT("data/labels/labels_v1.json"));M->SetStringField(TEXT("rules_sha1"),L.RulesSha);
    M->SetNumberField(TEXT("frames"),L.FramesRecorded);M->SetNumberField(TEXT("expected_frames"),Expected);
    M->SetNumberField(TEXT("components"),L.Comps.Num());M->SetNumberField(TEXT("static_pieces"),double(L.StaticPieces));M->SetNumberField(TEXT("dynamic_pieces"),double(L.DynamicPieces));
    auto Passes=MakeShared<FJsonObject>();for(const auto& P:PerPass)Passes->SetNumberField(P.Key,P.Value);M->SetObjectField(TEXT("raw_files_per_pass"),Passes);
    M->SetStringField(TEXT("label_time"),TEXT("one unjittered sample per frame at frame/fps + exposure_s/2 (mid-exposure of the RGB shutter); no AA, DOF or motion blur"));
    M->SetStringField(TEXT("raw_layers"),TEXT("raw/label_data/*.exr: R custom stencil (class id | 128 snow geometry), G scene depth cm (view z), B custom depth cm; raw/normal: world normal + 1 (UE axes x east, y south, z up); raw/velocity: RG = 4 + (current - previous screen position in NDC, x right, y up) since the previous label frame (1/fps). Offsets because MRQ post-process outputs clamp negative values to 0; raw/FinalImage: unused preview; v1.1: raw/surface: R wet (gloss decal opacity), G puddle, B 2*round(1000 slush) + snow cover (weather decal functions per pixel)"));
    M->SetStringField(TEXT("pieces"),TEXT("pieces_*.csv: oriented boxes per (component, instance) of 'pieces' classes, ENU metres; axes are unit ENU vectors of the instance x/y/z; group = native instance key (track id) when known"));
    if(WeatherEffects){const auto& W=WeatherEffects->Settings();auto Wx=MakeShared<FJsonObject>();
        Wx->SetNumberField(TEXT("wet"),W.Wet);Wx->SetNumberField(TEXT("puddles"),W.Puddles);Wx->SetNumberField(TEXT("rain"),W.Rain);Wx->SetNumberField(TEXT("snow"),W.Snow);
        Wx->SetNumberField(TEXT("slush"),W.Slush);Wx->SetNumberField(TEXT("snowfall"),W.Snowfall);Wx->SetNumberField(TEXT("spray"),W.Spray);Wx->SetNumberField(TEXT("lamp_demand"),W.LampDemand);
        M->SetObjectField(TEXT("weather_surface"),Wx);}
    M->SetNumberField(TEXT("image_width"),ImageWidth);M->SetNumberField(TEXT("image_height"),ImageHeight);M->SetNumberField(TEXT("frame_rate_hz"),ImageFps);M->SetNumberField(TEXT("exposure_s"),ExposureS);
    L.FinishShapes(M);
    Ok&=SaveLabelJson(M,L.Dir/TEXT("labels_manifest.json"));
    if(RunManifest){auto R=MakeShared<FJsonObject>();R->SetStringField(TEXT("status"),Ok?TEXT("complete"):TEXT("render_error"));R->SetStringField(TEXT("manifest"),TEXT("labels/labels_manifest.json"));RunManifest->SetObjectField(TEXT("labels"),R);}
    UE_LOG(LogTemp,Display,TEXT("TRUTHTRACKS_LABELS_FINISHED success=%d frames=%d expected=%d dynamic_pieces=%lld"),Ok?1:0,L.FramesRecorded,Expected,L.DynamicPieces);
    return Ok;
}

bool ATruthSimulation::IsLabelRendering() const {return Labels.IsValid()&&Labels->bRendering;}

bool ATruthSimulation::LabelPhase(FMoviePipelineOutputData& Results) {
    if(Labels&&Labels->bRendering) {   // label job finished: record it, then let the RGB job's results finish the run
        bDatasetWriteError|=!FinishLabelRender(Results);Results=Labels->RgbResults;return false;
    }
    if(!FParse::Param(FCommandLine::Get(),TEXT("TTLabels"))||bDatasetCancelled||bDatasetWriteError||!Results.bSuccess)return false;
    if(Labels&&Labels->RgbResults.bSuccess)return false;   // labels already rendered for this run
    Labels=MakeShared<FTruthLabels>();Labels->RgbResults=Results;
    // Start on the next core tick: the RGB executor is still unwinding inside this broadcast.
    FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateWeakLambda(this,[this](float){
        if(!StartLabelRender()){
            UE_LOG(LogTemp,Error,TEXT("TRUTHTRACKS_LABELS_FAILED_TO_START"));
            if(Labels){if(Labels->bRendering){Labels->bRendering=false;ImageTemporalSamples=Labels->SavedSamples;}Labels->Restore();}
            bDatasetWriteError=true;FMoviePipelineOutputData Rgb=Labels?Labels->RgbResults:FMoviePipelineOutputData();OnDatasetRenderFinished(Rgb);
        }
        return false;}),.2f);
    return true;
}
