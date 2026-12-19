// Validate XML files against an XML Schema with the JDK's built-in validator (no third-party code).
// Usage: java tools/XsdValidate.java <schema.xsd> <file.xml> [more.xml ...]
// Prints one JSON object per file: {"file":..., "valid":true|false, "errors":[...]}; exit 1 if any file is invalid.
import java.io.File;
import java.util.ArrayList;
import java.util.List;
import javax.xml.XMLConstants;
import javax.xml.transform.stream.StreamSource;
import javax.xml.validation.Schema;
import javax.xml.validation.SchemaFactory;
import javax.xml.validation.Validator;
import org.xml.sax.ErrorHandler;
import org.xml.sax.SAXParseException;

public class XsdValidate {
    static String esc(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ");
    }

    public static void main(String[] args) throws Exception {
        SchemaFactory f = SchemaFactory.newInstance(XMLConstants.W3C_XML_SCHEMA_NS_URI);
        Schema schema = f.newSchema(new File(args[0]));
        boolean all = true;
        for (int i = 1; i < args.length; i++) {
            final List<String> errors = new ArrayList<>();
            Validator v = schema.newValidator();
            v.setErrorHandler(new ErrorHandler() {
                public void warning(SAXParseException e) {}
                public void error(SAXParseException e) { if (errors.size() < 20) errors.add("line " + e.getLineNumber() + ": " + e.getMessage()); }
                public void fatalError(SAXParseException e) { errors.add("fatal line " + e.getLineNumber() + ": " + e.getMessage()); }
            });
            try {
                v.validate(new StreamSource(new File(args[i])));
            } catch (SAXParseException e) {
                // already recorded by fatalError
            }
            all &= errors.isEmpty();
            StringBuilder sb = new StringBuilder("{\"file\":\"" + esc(args[i]) + "\",\"valid\":" + errors.isEmpty() + ",\"errors\":[");
            for (int k = 0; k < errors.size(); k++) sb.append(k > 0 ? "," : "").append("\"").append(esc(errors.get(k))).append("\"");
            System.out.println(sb.append("]}"));
        }
        System.exit(all ? 0 : 1);
    }
}
