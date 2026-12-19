// SPDX-License-Identifier: MIT
// Original read-only diagnostic bridge. Engine graph/content remains Unreal-licensed.
#include "TruthAuthoringLibrary.h"
#include "Dom/JsonObject.h"
#include "Dom/JsonValue.h"
#include "Materials/Material.h"
#include "Materials/MaterialExpression.h"
#include "Materials/MaterialFunction.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "UObject/UnrealType.h"

namespace {
constexpr int32 MaxArray=4096,MaxDepth=12,MaxValues=32768;

bool CloudGraphOwner(const UObject* Owner) {
    if(!Owner)return false;
    const FString Path=Owner->GetPathName();
    if(Cast<UMaterial>(Owner))
        return Path==TEXT("/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud.m_SimpleVolumetricCloud");
    if(!Cast<UMaterialFunction>(Owner))return false;
    for(const TCHAR* Allowed:{
        TEXT("/Engine/Functions/Engine_MaterialFunctions01/Units/Km-to-Cm.Km-to-Cm"),
        TEXT("/Engine/Functions/Engine_MaterialFunctions02/Utility/BreakOutFloat3Components.BreakOutFloat3Components"),
        TEXT("/Engine/Functions/Engine_MaterialFunctions02/Utility/BreakOutFloat4Components.BreakOutFloat4Components"),
        TEXT("/Engine/Functions/Engine_MaterialFunctions02/Utility/MakeFloat3.MakeFloat3"),
        TEXT("/Engine/Functions/Engine_MaterialFunctions02/Utility/MakeFloat4.MakeFloat4")})
        if(Path==Allowed)return true;
    return false;
}

TSharedPtr<FJsonValue> ObjectValue(const UObject* Object) {
    if(!Object)return MakeShared<FJsonValueNull>();
    auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("$object"),Object->GetPathName());
    Row->SetStringField(TEXT("class"),Object->GetClass()->GetName());
    return MakeShared<FJsonValueObject>(Row);
}

struct FReadBudget {
    int32 Values=0;
    FString Error;
    TSharedPtr<FJsonValue> Fail(const FString& Why) {if(Error.IsEmpty())Error=Why;return nullptr;}

    TSharedPtr<FJsonValue> Read(const FProperty* Property,const void* Address,int32 Depth) {
        if(!Property||!Address||Depth>MaxDepth||++Values>MaxValues)return Fail(TEXT("Property traversal bound exceeded"));
        if(const auto* Bool=CastField<FBoolProperty>(Property))return MakeShared<FJsonValueBoolean>(Bool->GetPropertyValue(Address));
        if(const auto* Enum=CastField<FEnumProperty>(Property)) {
            const auto* Number=Enum->GetUnderlyingProperty();
            return MakeShared<FJsonValueNumber>(double(Number->GetSignedIntPropertyValue(Address)));
        }
        if(const auto* Number=CastField<FNumericProperty>(Property)) {
            if(Number->IsInteger()) {
                const bool Unsigned=CastField<FByteProperty>(Property)||CastField<FUInt16Property>(Property)||CastField<FUInt32Property>(Property)||CastField<FUInt64Property>(Property);
                const uint64 U=Unsigned?Number->GetUnsignedIntPropertyValue(Address):0;
                const int64 S=Unsigned?0:Number->GetSignedIntPropertyValue(Address);
                if((Unsigned&&U>9007199254740991ull)||(!Unsigned&&(S>9007199254740991ll||S<-9007199254740991ll))) {
                    auto Exact=MakeShared<FJsonObject>();Exact->SetStringField(TEXT("$integer"),Unsigned?FString::Printf(TEXT("%llu"),static_cast<unsigned long long>(U)):FString::Printf(TEXT("%lld"),static_cast<long long>(S)));
                    return MakeShared<FJsonValueObject>(Exact);
                }
            }
            const double Value=Number->IsFloatingPoint()?Number->GetFloatingPointPropertyValue(Address):double(Number->GetSignedIntPropertyValue(Address));
            if(!FMath::IsFinite(Value))return Fail(TEXT("Nonfinite reflected number"));
            return MakeShared<FJsonValueNumber>(Value);
        }
        if(const auto* Object=CastField<FObjectPropertyBase>(Property))return ObjectValue(Object->GetObjectPropertyValue(Address));
        if(const auto* Name=CastField<FNameProperty>(Property))return MakeShared<FJsonValueString>(Name->GetPropertyValue(Address).ToString());
        if(const auto* String=CastField<FStrProperty>(Property))return MakeShared<FJsonValueString>(String->GetPropertyValue(Address));
        if(const auto* Text=CastField<FTextProperty>(Property))return MakeShared<FJsonValueString>(Text->GetPropertyValue(Address).ToString());
        if(const auto* Array=CastField<FArrayProperty>(Property)) {
            FScriptArrayHelper Helper(Array,Address);if(Helper.Num()>MaxArray)return Fail(TEXT("Reflected array exceeds4096"));
            TArray<TSharedPtr<FJsonValue>> Rows;Rows.Reserve(Helper.Num());
            for(int32 I=0;I<Helper.Num();++I){auto Row=Read(Array->Inner,Helper.GetRawPtr(I),Depth+1);if(!Row)return nullptr;Rows.Add(Row);}
            return MakeShared<FJsonValueArray>(Rows);
        }
        if(const auto* Struct=CastField<FStructProperty>(Property)) {
            auto Row=MakeShared<FJsonObject>();auto Fields=MakeShared<FJsonObject>();
            Row->SetStringField(TEXT("$struct"),Struct->Struct->GetName());
            for(TFieldIterator<FProperty> It(Struct->Struct,EFieldIteratorFlags::IncludeSuper);It;++It) {
                const FProperty* Field=*It;TSharedPtr<FJsonValue> Item;
                if(Field->ArrayDim>1) {
                    if(Field->ArrayDim>MaxArray)return Fail(TEXT("Struct static array bound exceeded"));
                    TArray<TSharedPtr<FJsonValue>> Items;
                    for(int32 I=0;I<Field->ArrayDim;++I){auto V=Read(Field,Field->ContainerPtrToValuePtr<void>(Address,I),Depth+1);if(!V)return nullptr;Items.Add(V);}
                    Item=MakeShared<FJsonValueArray>(Items);
                } else Item=Read(Field,Field->ContainerPtrToValuePtr<void>(Address),Depth+1);
                if(!Item)return nullptr;Fields->SetField(Field->GetName(),Item);
            }
            Row->SetObjectField(TEXT("fields"),Fields);
            FString Export;Property->ExportTextItem_Direct(Export,Address,nullptr,nullptr,PPF_None);
            if(Export.Len()>131072)return Fail(TEXT("Struct text bound exceeded"));
            Row->SetStringField(TEXT("export_text"),Export);return MakeShared<FJsonValueObject>(Row);
        }
        // Rare UI-only/soft-reference property types retain exact typed text.
        // Connection structs above never take this fallback.
        FString Export;Property->ExportTextItem_Direct(Export,Address,nullptr,nullptr,PPF_None);
        if(Export.Len()>131072)return Fail(TEXT("Property text bound exceeded"));
        auto Row=MakeShared<FJsonObject>();Row->SetStringField(TEXT("$export_text"),Export);
        Row->SetStringField(TEXT("cpp_type"),Property->GetCPPType());return MakeShared<FJsonValueObject>(Row);
    }
};
}

FString UTruthAuthoringLibrary::ReadCloudGraphPropertyJson(UObject* GraphOwner,UObject* Subject,FName PropertyName) {
    auto Proof=MakeShared<FJsonObject>();Proof->SetStringField(TEXT("model"),TEXT("truthtracks_cloud_graph_property_readback_v1"));
    auto Reject=[&](const FString& Why){Proof->SetBoolField(TEXT("passed"),false);Proof->SetStringField(TEXT("error"),Why);};
    const auto* Material=Cast<UMaterial>(GraphOwner);
    const bool AllowedSubject=GraphOwner&&Subject&&(Subject==GraphOwner||
        (Cast<UMaterialExpression>(Subject)&&Subject->IsIn(GraphOwner))||
        (Material&&Subject==Material->GetEditorOnlyData()));
    if(!IsInGameThread()||!CloudGraphOwner(GraphOwner)||!AllowedSubject||PropertyName.IsNone()||PropertyName.ToString().Len()>128)
        Reject(TEXT("Read requires the allowlisted installed cloud owner and its own expression/editor data"));
    else if(const FProperty* Property=FindFProperty<FProperty>(Subject->GetClass(),PropertyName)) {
        FReadBudget Budget;TSharedPtr<FJsonValue> Value;
        if(Property->ArrayDim>1) {
            if(Property->ArrayDim>MaxArray)Budget.Error=TEXT("Object static array bound exceeded");
            else {
                TArray<TSharedPtr<FJsonValue>> Rows;
                for(int32 I=0;I<Property->ArrayDim;++I){auto Row=Budget.Read(Property,Property->ContainerPtrToValuePtr<void>(Subject,I),0);if(!Row)break;Rows.Add(Row);}
                if(Budget.Error.IsEmpty())Value=MakeShared<FJsonValueArray>(Rows);
            }
        } else Value=Budget.Read(Property,Property->ContainerPtrToValuePtr<void>(Subject),0);
        if(!Value||!Budget.Error.IsEmpty())Reject(Budget.Error.IsEmpty()?TEXT("No reflected value"):Budget.Error);
        else {
            Proof->SetBoolField(TEXT("passed"),true);Proof->SetStringField(TEXT("owner"),GraphOwner->GetPathName());
            Proof->SetStringField(TEXT("subject"),Subject->GetPathName());Proof->SetStringField(TEXT("property"),Property->GetName());
            Proof->SetStringField(TEXT("cpp_type"),Property->GetCPPType());Proof->SetField(TEXT("value"),Value);
            Proof->SetNumberField(TEXT("values_read"),Budget.Values);
        }
    } else Reject(TEXT("Named FProperty was not found"));
    FString Text;auto Writer=TJsonWriterFactory<>::Create(&Text);FJsonSerializer::Serialize(Proof,Writer);return Text;
}
